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

from proto_tools.utils.deadlines import sleep_within_deadline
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

# Our own status for a reply we could not read: the server was down, or answered with an error page.
# The search waits it out, since ColabFold outages are usually brief, but not past the limit.
_UNREACHABLE = "UNREACHABLE"
_UNREACHABLE_LIMIT_SECONDS = 1800.0
# A search the server has been running this long is stuck rather than slow.
_RUNNING_LIMIT_SECONDS = 7200.0
# A recorded ticket worth polling again, rather than submitting the search afresh.
_RESUMABLE_STATUSES = frozenset({"PENDING", "RUNNING", "COMPLETE"})
_STATUS_LINE_INTERVAL_SECONDS = 300.0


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
    """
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
    """Make a request and read its reply as a status, reporting an unreadable one as unreachable."""
    try:
        response = _request(method, url, user_agent, **kwargs)
    except RuntimeError as exc:
        return {"status": _UNREACHABLE, "detail": str(exc)}
    try:
        return dict(response.json())
    except ValueError:
        return {"status": _UNREACHABLE, "detail": f"HTTP {response.status_code}: {response.text[:200]}"}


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


def _download(ticket_id: str, destination: Path, user_agent: str) -> None:
    """Fetch a finished ticket's alignments and unpack them beside it."""
    response = _request("GET", f"{MSA_SERVER_URL}/result/download/{ticket_id}", user_agent, stream=True)
    archive = destination / "out.tar.gz"
    destination.mkdir(parents=True, exist_ok=True)
    with archive.open("wb") as handle:
        for block in response.iter_content(chunk_size=1 << 20):
            handle.write(block)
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
    with something other than a status, is waited out for up to 30 minutes. A search running for 2
    hours is treated as stuck.

    When the host bound a resume store (:mod:`proto_tools.utils.resumable`), the ticket is recorded
    as soon as it is issued, and a rerun of the same search polls that ticket instead of
    submitting again.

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
        RuntimeError: If the server reported an error, stayed unreachable for 30 minutes, ran the
            search for 2 hours, or did not finish within ``timeout``.
    """
    mode = search_mode(use_env, use_pairing, pairing_strategy)
    destination = Path(f"{prefix}_{mode}")
    agent = user_agent_for(client_identity)
    key = _resume_key(sequences, mode, use_pairing)

    def submit() -> tuple[dict[str, Any], str | None]:
        reply = _submit(sequences, mode, use_pairing, agent)
        issued: str | None = reply.get("id")
        if issued:
            remember(key, issued)
        return reply, issued

    ticket_id = recall(key)
    status = _poll(ticket_id, agent) if ticket_id else None
    if status is not None and status.get("status") not in _RESUMABLE_STATUSES | {_UNREACHABLE}:
        # The server no longer knows the recorded ticket (it expired or was lost), so search afresh.
        logger.info("Recorded MSA ticket %s answered %s; submitting the search again", ticket_id, status.get("status"))
        status = None
    if status is None:
        logger.update_status("Submitting MSA search")  # type: ignore[attr-defined]
        status, ticket_id = submit()

    started = last_readable = time.monotonic()
    running_since: float | None = None
    reported: tuple[str, float] | None = None
    while (state := str(status.get("status", "ERROR"))) in _TRANSIENT_STATUSES | {_UNREACHABLE}:
        now = time.monotonic()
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
            running_since = None
        else:
            status = _poll(ticket_id, agent)

    if state != "COMPLETE":
        detail = status.get("detail") or status.get("error") or ""
        raise RuntimeError(f"MSA server returned {state} for a {mode} search{f': {detail}' if detail else ''}")

    if ticket_id is None:
        raise RuntimeError(f"MSA server reported COMPLETE for a {mode} search without issuing a ticket")

    logger.update_status("Downloading MSAs")  # type: ignore[attr-defined]
    _download(ticket_id, destination, agent)
    logger.debug("Remote MSA search finished: %d sequence(s), mode %s", len(sequences), mode)
    return destination
