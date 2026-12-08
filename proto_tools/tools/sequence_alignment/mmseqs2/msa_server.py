"""proto_tools/tools/sequence_alignment/mmseqs2/msa_server.py.

The ColabFold MSA server exchange: submit sequences, poll a ticket, download alignments.

Which sequences to search and where the alignments land belongs to :mod:`remote_search`.

Based on ColabFold's MSA search implementation
(https://github.com/sokrypton/ColabFold @ 1f8fd1a, ``colabfold/colabfold.py``, ``run_mmseqs2``),
MIT licensed. Runs in the main process.
"""

import hashlib
import json
import logging
import random
import tarfile
import time
from pathlib import Path
from typing import Any

import requests

from proto_tools.utils.deadlines import check_deadline, sleep_within_deadline
from proto_tools.utils.http_session import user_agent_for
from proto_tools.utils.resumable import recall, remember

logger = logging.getLogger(__name__)

MSA_SERVER_URL = "https://api.colabfold.com"


# Server-side statuses. Waiting helps only where the condition is expected to clear.
_TRANSIENT_STATUSES = frozenset({"UNKNOWN", "RATELIMIT", "PENDING", "RUNNING", "MAINTENANCE"})
_RATE_LIMITED_STATUSES = frozenset({"RATELIMIT", "MAINTENANCE"})

_REQUEST_TIMEOUT_SECONDS = 30.0
# Matches ColabFold's own client, which waits 5-10s between polls of a ticket.
_POLL_INTERVAL_SECONDS = 5.0
_RATE_LIMIT_INTERVAL_SECONDS = 10.0
# Spreads concurrent searches so a fanned-out batch does not resubmit in lockstep.
_MAX_JITTER_SECONDS = 5.0
# Network faults only; a status the server reported is handled by the poll loop.
_MAX_REQUEST_ATTEMPTS = 3

# Our own status for a server that could not be reached, or answered with an outage page.
# The search waits it out, since ColabFold outages are usually brief, but not past the limit.
_UNREACHABLE = "UNREACHABLE"
_UNREACHABLE_LIMIT_SECONDS = 1800.0
_WAITING_STATUSES = _TRANSIENT_STATUSES | {_UNREACHABLE}
# A search the server has been running this long is stuck rather than slow.
_RUNNING_LIMIT_SECONDS = 7200.0
# The server answers UNKNOWN when it holds no job for a ticket. Its own client waits on that, so a
# brief one is waited out, but a ticket it stays unknown for has been lost and is searched afresh.
_LOST_TICKET_SECONDS = 300.0
# Statuses of a ticket the server holds work for, the only ones worth recording or resuming.
_LIVE_STATUSES = frozenset({"PENDING", "RUNNING", "COMPLETE"})
_STATUS_LINE_INTERVAL_SECONDS = 300.0


def _is_outage(status_code: int) -> bool:
    """Whether a reply that is not a status means the server is down, rather than refusing."""
    return status_code >= 500 or status_code in (408, 429)


def _sleep_with_jitter(seconds: float) -> None:
    """Wait, spreading concurrent searches so they do not resubmit in lockstep."""
    jitter = random.uniform(0, _MAX_JITTER_SECONDS)  # noqa: S311 -- not for cryptographic use
    sleep_within_deadline(seconds + jitter, "waiting on the MSA server")


def _request(method: str, url: str, user_agent: str, **kwargs: Any) -> requests.Response:
    """Make one HTTP request, retrying a network fault but not a reply.

    Args:
        method (str): HTTP method.
        url (str): Full URL.
        user_agent (str): Identifies the caller to the server.
        kwargs (Any): Passed to :func:`requests.request`.

    Returns:
        requests.Response: The server's reply.

    Raises:
        RuntimeError: If every attempt failed to reach the server.
        RunStopped: If the host stopped the run, so nothing more is sent.
    """
    check_deadline("calling the MSA server")
    headers = {"User-Agent": user_agent, **kwargs.pop("headers", {})}
    last: Exception | None = None
    endpoint = url.split("?", 1)[0]
    for attempt in range(_MAX_REQUEST_ATTEMPTS):
        try:
            response = requests.request(method, url, headers=headers, timeout=_REQUEST_TIMEOUT_SECONDS, **kwargs)
            if attempt:
                logger.info(
                    "MSA request recovered: %s %s, attempt %d/%d, HTTP %d",
                    method,
                    endpoint,
                    attempt + 1,
                    _MAX_REQUEST_ATTEMPTS,
                    response.status_code,
                )
            return response
        except requests.RequestException as exc:  # noqa: PERF203 -- retry loop
            last = exc
            if attempt < _MAX_REQUEST_ATTEMPTS - 1:
                logger.info(
                    "MSA request %s %s: %s on attempt %d/%d; retrying, search not yet failed",
                    method,
                    endpoint,
                    type(exc).__name__,
                    attempt + 1,
                    _MAX_REQUEST_ATTEMPTS,
                )
                _sleep_with_jitter(_POLL_INTERVAL_SECONDS * 2**attempt)
    raise RuntimeError(
        f"MSA server unreachable after {_MAX_REQUEST_ATTEMPTS} attempts ({method} {endpoint}): {last}"
    ) from last


def search_mode(use_env: bool, use_pairing: bool, pairing_strategy: str = "greedy") -> str:
    """Build the server's mode string for the requested search.

    The mode also names the directory the alignments are written to.

    Args:
        use_env (bool): Search the metagenomic database as well.
        use_pairing (bool): Pair alignments across a complex's chains.
        pairing_strategy (str): ``"greedy"`` pairs a species present in at least two chains,
            ``"complete"`` only one present in every chain. Ignored without pairing.

    Returns:
        str: Mode string, e.g. ``"env"``, ``"all"``, ``"pairgreedy-env"``, ``"paircomplete"``.
    """
    if use_pairing:
        mode = "paircomplete" if pairing_strategy == "complete" else "pairgreedy"
        return f"{mode}-env" if use_env else mode
    return "env" if use_env else "all"


def unique_sequences(sequences: list[str]) -> list[str]:
    """Deduplicate sequences, preserving first-occurrence order.

    The server answers once per distinct query, so identical chains are submitted once.

    Args:
        sequences (list[str]): Sequences as the caller supplied them.

    Returns:
        list[str]: The distinct sequences, first-occurrence order preserved.
    """
    return list(dict.fromkeys(sequences))


def _submit(sequences: list[str], mode: str, use_pairing: bool, user_agent: str) -> dict[str, Any]:
    """Hand the sequences to the server and take a ticket for them."""
    # The server expects a FASTA body whose identifiers are the arbitrary counter it echoes back.
    query = "".join(f">{index}\n{sequence}\n" for index, sequence in enumerate(unique_sequences(sequences), start=101))
    endpoint = "ticket/pair" if use_pairing else "ticket/msa"
    return _status_of("POST", f"{MSA_SERVER_URL}/{endpoint}", user_agent, data={"q": query, "mode": mode})


def _poll(ticket_id: str, user_agent: str) -> dict[str, Any]:
    """Ask after a ticket already taken."""
    return _status_of("GET", f"{MSA_SERVER_URL}/ticket/{ticket_id}", user_agent)


def _status_of(method: str, url: str, user_agent: str, **kwargs: Any) -> dict[str, Any]:
    """Make a request and read its reply as a status.

    A server that cannot be reached, or answers with an outage page, reads as unreachable. Any
    other reply that is not a status is a refusal, which the server sends as plain text.
    """
    try:
        response = _request(method, url, user_agent, **kwargs)
    except RuntimeError as exc:
        return {"status": _UNREACHABLE, "detail": str(exc)}
    try:
        reply = response.json()
    except ValueError:
        reply = None
    if isinstance(reply, dict) and "status" in reply:
        return reply
    status = _UNREACHABLE if _is_outage(response.status_code) else "ERROR"
    return {"status": status, "detail": f"HTTP {response.status_code}: {response.text[:200]}"}


def _resume_key(sequences: list[str], mode: str, use_pairing: bool) -> str:
    """Name a search by exactly what is submitted, so a rerun finds the ticket for the same work."""
    digest = hashlib.sha256(json.dumps([mode, use_pairing, unique_sequences(sequences)]).encode()).hexdigest()
    return f"colabfold:{digest}"


def _duration(seconds: float) -> str:
    """Render elapsed seconds as ``1h12m``, ``4m`` or ``30s``."""
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m"
    return f"{minutes}m" if minutes else f"{secs}s"


def _fetch_archive(ticket_id: str, archive: Path, user_agent: str) -> str | None:
    """Save a finished ticket's archive, returning ``None`` once saved or the outage that stopped it.

    Raises:
        RuntimeError: If the server refused the download.
    """
    try:
        response = _request("GET", f"{MSA_SERVER_URL}/result/download/{ticket_id}", user_agent, stream=True)
    except RuntimeError as exc:
        return str(exc)
    try:
        if response.status_code == 200:
            with archive.open("wb") as handle:
                for block in response.iter_content(chunk_size=1 << 20):
                    handle.write(block)
            return None
        problem = f"HTTP {response.status_code}: {response.text[:200]}"
    except requests.RequestException as exc:
        return f"download interrupted: {exc}"
    finally:
        response.close()
    if not _is_outage(response.status_code):
        raise RuntimeError(f"MSA server refused the download of ticket {ticket_id}: {problem}")
    return problem


def _download(ticket_id: str, destination: Path, user_agent: str, wait_seconds: float) -> None:
    """Fetch a finished ticket's alignments and unpack them beside it, waiting out an outage.

    Args:
        ticket_id (str): The finished ticket.
        destination (Path): Directory to unpack into.
        user_agent (str): Identifies the caller to the server.
        wait_seconds (float): How long an outage may be waited out before giving up.

    Raises:
        RuntimeError: If the server refused the download, or an outage outlasted ``wait_seconds``.
    """
    destination.mkdir(parents=True, exist_ok=True)
    archive = destination / "out.tar.gz"
    give_up = time.monotonic() + wait_seconds
    while (problem := _fetch_archive(ticket_id, archive, user_agent)) is not None:
        if time.monotonic() > give_up:
            raise RuntimeError(f"MSA server unreachable for {_duration(wait_seconds)} while downloading: {problem}")
        _sleep_with_jitter(_POLL_INTERVAL_SECONDS)
    with tarfile.open(archive) as tar:
        # filter="data" refuses members that would write outside the destination directory.
        tar.extractall(destination, filter="data")
    archive.unlink(missing_ok=True)


def run_remote_msa_search(
    sequences: list[str],
    prefix: str | Path,
    *,
    use_env: bool = False,
    use_pairing: bool = False,
    pairing_strategy: str = "greedy",
    client_identity: str | None = None,
    timeout: float | None = None,
) -> Path:
    """Search the ColabFold server for alignments and return the directory holding them.

    Waits while the server reports a transient condition (queued, running, rate limited, under
    maintenance) and fails immediately on any other. A server that cannot be reached, or answers
    with an outage page, is waited out for up to 30 minutes, the download included. A search
    running for 2 hours is treated as stuck, and a ticket the server stops knowing for 5 minutes
    is searched afresh.

    When the host bound a resume store (:mod:`proto_tools.utils.resumable`), a ticket is recorded
    as soon as the server takes the work, and a rerun of the same search polls that ticket instead
    of submitting again. A recorded ticket the server no longer holds is searched afresh.

    Args:
        sequences (list[str]): Query sequences.
        prefix (str | Path): Path prefix; results land in ``{prefix}_{mode}``.
        use_env (bool): Search the metagenomic database as well.
        use_pairing (bool): Pair alignments across a complex's chains.
        pairing_strategy (str): ``"greedy"`` or ``"complete"``; ignored without pairing.
        client_identity (str | None): Who asked, when the call came from elsewhere.
        timeout (float | None): Seconds to wait for this query; ``None`` waits indefinitely.

    Returns:
        Path: Directory holding the alignments.

    Raises:
        RuntimeError: If the server reported an error or refused a request, stayed unreachable
            for 30 minutes, ran the search for 2 hours, or did not finish within ``timeout``.
        RunStopped: If the host stopped the run; no request is sent after that.
    """
    mode = search_mode(use_env, use_pairing, pairing_strategy)
    destination = Path(f"{prefix}_{mode}")
    agent = user_agent_for(client_identity)
    key = _resume_key(sequences, mode, use_pairing)

    def submit() -> tuple[dict[str, Any], str | None]:
        reply = _submit(sequences, mode, use_pairing, agent)
        return reply, reply.get("id")

    started = last_readable = time.monotonic()
    ticket_id = recall(key)
    # A recorded ticket is unconfirmed until the server answers it with a live status. Until then,
    # ERROR or UNKNOWN means it expired, not that the search failed.
    unconfirmed = ticket_id is not None
    recorded = ticket_id
    if ticket_id:
        status = _poll(ticket_id, agent)
    else:
        logger.update_status("Submitting MSA search")  # type: ignore[attr-defined]
        status, ticket_id = submit()

    running_since: float | None = None
    unknown_since: float | None = None
    reported: tuple[str, float] | None = None
    while True:
        state = str(status.get("status", "ERROR"))
        now = time.monotonic()
        if state in _LIVE_STATUSES:
            unconfirmed = False
            # Only a ticket the server holds work for is worth resuming.
            if ticket_id is not None and ticket_id != recorded:
                remember(key, ticket_id)
                recorded = ticket_id
        if state == "UNKNOWN":
            unknown_since = now if unknown_since is None else unknown_since
        elif state != _UNREACHABLE:
            unknown_since = None
        lost = ticket_id is not None and (
            (unconfirmed and state in {"ERROR", "UNKNOWN"})
            or (unknown_since is not None and now - unknown_since > _LOST_TICKET_SECONDS)
        )
        if lost:
            logger.info("MSA ticket %s answered %s; submitting the search again", ticket_id, state)
            status, ticket_id = submit()
            unconfirmed, running_since, unknown_since = False, None, None
            continue
        if state not in _WAITING_STATUSES:
            break
        if state == _UNREACHABLE:
            if now - last_readable > _UNREACHABLE_LIMIT_SECONDS:
                raise RuntimeError(
                    f"MSA server unreachable for {_duration(_UNREACHABLE_LIMIT_SECONDS)}: {status.get('detail', '')}"
                )
        else:
            last_readable = now
        if state == "RUNNING":
            running_since = running_since if running_since is not None else now
            if now - running_since > _RUNNING_LIMIT_SECONDS:
                raise RuntimeError(
                    f"MSA server ran a {mode} search for {_duration(now - running_since)} without finishing"
                )
        if timeout is not None and now - started > timeout:
            raise RuntimeError(f"MSA server did not finish within {timeout:.0f}s (last status {state})")
        if reported is None or reported[0] != state or now - reported[1] >= _STATUS_LINE_INTERVAL_SECONDS:
            logger.update_status(f"MSA search {state.lower()} at ColabFold, {_duration(now - started)}")  # type: ignore[attr-defined]
            reported = (state, now)
        _sleep_with_jitter(_RATE_LIMIT_INTERVAL_SECONDS if state in _RATE_LIMITED_STATUSES else _POLL_INTERVAL_SECONDS)
        # Rate limiting and maintenance refuse the work outright, so the search is resubmitted.
        if state in _RATE_LIMITED_STATUSES or ticket_id is None:
            status, ticket_id = submit()
            running_since, unknown_since = None, None
        else:
            status = _poll(ticket_id, agent)

    if state != "COMPLETE":
        detail = status.get("detail") or status.get("error") or ""
        raise RuntimeError(f"MSA server returned {state} for a {mode} search{f': {detail}' if detail else ''}")

    if ticket_id is None:
        raise RuntimeError(f"MSA server reported COMPLETE for a {mode} search without issuing a ticket")

    logger.update_status("Downloading MSAs")  # type: ignore[attr-defined]
    # The download is part of the caller's wait, so an outage during it is waited out only as long as that allows.
    wait = _UNREACHABLE_LIMIT_SECONDS
    if timeout is not None:
        wait = max(min(wait, timeout - (time.monotonic() - started)), 0.0)
    _download(ticket_id, destination, agent, wait)
    logger.debug("Remote MSA search finished: %d sequence(s), mode %s", len(sequences), mode)
    return destination
