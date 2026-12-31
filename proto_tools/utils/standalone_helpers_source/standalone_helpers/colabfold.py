"""Run folds on a resident colabfold server for ``standalone_colabfold/`` worker scripts.

The shared ``colabfold`` environment installs a colabfold-binaries release at
``<site-packages>/colabfold_binaries/`` (``bin/cf-af3`` and siblings, plus ``manifest.json``):
the CUDA build on Linux and the Metal build on Apple silicon. Starting a ``cf-*`` binary with
``--serve=<dir>`` keeps one model loaded on one device so subsequent ``--server=<dir>`` calls
run warm folds that are byte-identical to cold ones. :func:`fold` starts the server on first
use, restarts it if it exits or if the toolkit, model, flags, or device change, and stops it
when the worker exits (including on SIGTERM) or moves off its device. Server output is logged
at debug level rather than written to a file.

Each toolkit stores all colabfold files under ``<require_weights_dir(toolkit)>/colabfold/``,
never under ``$HOME``:

- weights and their decompressed copies alongside them (``--weights-dir``);
- ``ccd/``, chemical components fetched from RCSB (``--ccd-dir``);
- ``cache/``, Metal's per-port GEMM cache (``XDG_CACHE_HOME``);
- ``cuda-cache/``, the CUDA driver JIT cache (``CUDA_CACHE_PATH``).

Server startups serialize on a lock in that directory so concurrent workers on a cold cache
download and unpack weights only once. ``standalone_colabfold/`` scripts re-export
:func:`to_device` and :func:`get_memory_stats` for DeviceManager.
"""

from __future__ import annotations

import atexit
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sysconfig
import tempfile
import threading
from collections import deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import IO, Any

from .device import get_subprocess_device_env
from .proto_logging import get_logger
from .weights import file_lock, require_weights_dir

logger = get_logger(__name__)

# Every output a fold writes is named from its --out stem; a fixed stem keeps warm folds byte-identical.
_STEM = "fold"


def _summary_score(summary: dict[str, Any]) -> float | None:
    """Return the ranking score a summary carries, or ``None`` for a binary that writes none."""
    score = summary.get("ranking_score")
    return None if score is None else float(score)


def _ranking_scores(directory: Path, rounded: list[float | None]) -> list[float | None]:
    """Return each sample's ranking score, in the order :meth:`_Server.fold` reads samples.

    ``cf-af3`` writes the score into every ``_summary_confidences.json`` with ``%.2f``, which ties
    samples it ranks apart: five samples of one fold all read ``0.03`` while differing in the fifth
    decimal. It keeps the full-precision score only in ``<stem>_ranking_scores.csv``, one row per
    ``(seed, sample)``, and writes that file only for a fold with several samples or seeds. Rows are
    matched by sorting them on ``(seed, sample)``, which is the order the sample files are read in,
    rather than trusting the order they were written in.

    Args:
        directory (Path): The fold's output directory.
        rounded (list[float | None]): Each sample's score as its summary carries it, ``None`` for a
            binary whose trimmed summary carries none.

    Returns:
        list[float | None]: One score per sample, falling back to ``rounded`` when no usable CSV was
            written.
    """
    count = len(rounded)
    path = directory / f"{_STEM}_ranking_scores.csv"
    if not path.exists():
        # Expected for one sample, and for a binary that scores nothing; otherwise the ranking loses precision.
        if count > 1 and any(score is not None for score in rounded):
            logger.warning(
                "No %s for %d samples; ranking on the scores cf-af3 rounded into each summary", path.name, count
            )
        return rounded
    try:
        rows = sorted(
            csv.DictReader(path.read_text().splitlines()), key=lambda row: (int(row["seed"]), int(row["sample"]))
        )
        scores: list[float | None] = [float(row["ranking_score"]) for row in rows]
    except (KeyError, TypeError, ValueError):
        logger.warning("Ignoring unreadable %s; ranking on the scores cf-af3 rounded into each summary", path.name)
        return rounded
    if len(scores) != count:
        logger.warning(
            "%s has %d rows for %d samples; ranking on the rounded summary scores", path.name, len(scores), count
        )
        return rounded
    return scores


# A server's output is logged up to this many lines, so a chatty one cannot fill the worker's log.
_MAX_LOGGED_LINES = 200


def install_root() -> Path:
    """Return the installed colabfold-binaries directory (``<site-packages>/colabfold_binaries``).

    Returns:
        Path: Directory containing ``bin/`` and ``manifest.json``.

    Raises:
        RuntimeError: If colabfold-binaries is not installed in this environment.
    """
    root = Path(sysconfig.get_paths()["purelib"]) / "colabfold_binaries"
    if not (root / "manifest.json").is_file():
        raise RuntimeError(f"colabfold-binaries is not installed at {root}; rebuild the colabfold env")
    return root


def manifest() -> dict[str, Any]:
    """Return the parsed ``manifest.json`` for the installed release (version, variant, platform, pinned commits).

    Returns:
        dict[str, Any]: Parsed manifest dictionary.
    """
    release: dict[str, Any] = json.loads((install_root() / "manifest.json").read_text())
    return release


def files_dir(toolkit: str) -> Path:
    """Return the directory storing all colabfold files for ``toolkit``.

    Args:
        toolkit (str): Toolkit name whose weights directory holds it (e.g. ``"boltz2"``).

    Returns:
        Path: ``<require_weights_dir(toolkit)>/colabfold``.
    """
    return Path(require_weights_dir(toolkit)) / "colabfold"


def _file_flags(files: Path) -> list[str]:
    """Return CLI flags pointing ``cf-*`` weights and CCD directories into ``files``."""
    return [f"--weights-dir={files}", f"--ccd-dir={files / 'ccd'}"]


def _written_input_flags(tmp: Path, input_files: Mapping[str, Sequence[str]]) -> list[str]:
    """Write input file contents into ``tmp`` and return the corresponding CLI flags.

    Ports that read alignments from files rather than inline in the job expect one path per chain
    copy, comma-joined (``--a3m=a.a3m,b.a3m``), in the same order as the job's chains.

    Args:
        tmp (Path): Temporary directory for the fold, which outlives the subprocess call.
        input_files (Mapping[str, Sequence[str]]): Mapping from flag name without dashes
            (e.g. ``"a3m"``) to the sequence of file contents to write.

    Returns:
        list[str]: One ``--<flag>=<path>[,<path>...]`` flag for each non-empty entry.
    """
    written = []
    for flag, contents in input_files.items():
        if not contents:
            continue
        paths = []
        for index, text in enumerate(contents):
            path = tmp / f"{flag}-{index}.a3m"
            path.write_text(text)
            paths.append(str(path))
        written.append(f"--{flag}={','.join(paths)}")
    return written


def _file_env(files: Path) -> dict[str, str]:
    """Return environment variables pointing ``cf-*`` cache directories into ``files``."""
    return {"XDG_CACHE_HOME": str(files / "cache"), "CUDA_CACHE_PATH": str(files / "cuda-cache")}


class _Server:
    """Resident ``cf-*`` server process holding one model on one device."""

    def __init__(self, toolkit: str, binary: str, model: str, device: str, flags: tuple[str, ...]) -> None:
        self.signature = (toolkit, binary, model, device, flags)
        self.binary = str(install_root() / "bin" / binary)
        self.files = files_dir(toolkit)
        try:
            self.files.mkdir(parents=True, exist_ok=True)
        except PermissionError as error:
            raise PermissionError(
                f"{toolkit}: the colabfold backend keeps its weights and caches in {self.files}, which is not "
                f"writable. Point PROTO_{toolkit.upper()}_WEIGHTS_DIR at a directory you can write to."
            ) from error
        self.name = binary
        self.process: subprocess.Popen[str] | None = None
        self._tail: deque[str] = deque(maxlen=20)  # the server's last output, for error messages
        self._ready = threading.Event()
        self._reader: threading.Thread | None = None
        # Resolved, because the binary prints its directory with symlinks resolved (macOS's temp dir is one).
        self.dir = Path(tempfile.mkdtemp(prefix=f"colabfold-{binary}-")).resolve()
        try:  # from here on, any failure (a SIGTERM included) removes self.dir
            argv = [self.binary, f"--model={model}", f"--serve={self.dir}", *_file_flags(self.files), *flags]
            logger.info("Starting %s --model=%s on %s", binary, model, device)
            with file_lock(self.files / ".serve.lock", progress=self.files):
                self.process = subprocess.Popen(  # noqa: S603
                    argv,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    env={**get_subprocess_device_env(device), **_file_env(self.files)},
                )
                assert self.process.stdout is not None  # noqa: S101 -- narrows the pipe's type
                self._reader = threading.Thread(target=self._read_output, args=(self.process.stdout,), daemon=True)
                self._reader.start()
                self._wait_until_serving(self.process)
        except BaseException:
            self.stop()
            raise

    def _read_output(self, stream: IO[str]) -> None:
        """Stream server output to debug logs, retain tail lines, and signal readiness."""
        ready = f"serving {self.dir}"
        for count, raw in enumerate(stream):
            line = raw.rstrip("\n").rsplit("\r", 1)[-1]  # of a progress line redrawn in place, its last state
            self._tail.append(line)
            if line.endswith(ready):
                self._ready.set()
            if count < _MAX_LOGGED_LINES:
                logger.debug("%s: %s", self.name, line)
            elif count == _MAX_LOGGED_LINES:
                logger.debug("%s: further output is not logged", self.name)

    def _last_output(self) -> str:
        """Return the server's recent output lines, draining the reader thread if it has exited."""
        if self._reader is not None and self.exit_status is not None:
            self._reader.join(timeout=5)
        return "\n".join(self._tail)

    @property
    def exit_status(self) -> int | None:
        """Return the server's exit status, or ``None`` if it is still running."""
        return None if self.process is None else self.process.poll()

    def _wait_until_serving(self, process: subprocess.Popen[str]) -> None:
        """Block until the server prints its ready line (first startup may download weights)."""
        while not self._ready.wait(timeout=0.2) and process.poll() is None:
            pass
        if process.poll() is not None:
            raise RuntimeError(
                f"{self.name} exited with status {process.returncode} before serving:\n{self._last_output()}"
            )

    def fold(
        self,
        job: dict[str, Any],
        flags: list[str],
        suffix: str = ".cif",
        input_files: Mapping[str, Sequence[str]] | None = None,
    ) -> list[dict[str, Any]]:
        """Fold one job on the server and return its sample outputs.

        Because the client featurizes the job in its own process, it receives the same file flags
        and cache environment variables as the server.

        Args:
            job (dict[str, Any]): AlphaFold 3 input job payload.
            flags (list[str]): Per-fold CLI flags (e.g. ``--seed=7`` or ``--save-pde``).
            suffix (str): Output file extension selecting the structure format. Only ``cf-af3``
                writes mmCIF on every build; ``cf-af2`` and ``cf-ef2`` only write PDB on Apple
                silicon, so both use ``".pdb"`` on all builds for consistency.
            input_files (Mapping[str, Sequence[str]] | None): Alignments read from files rather
                than inline in the job, keyed by flag name and written to the fold's temp dir.

        Returns:
            list[dict[str, Any]]: One dict per sample (``--samples`` per seed), ordered by seed
                then sample index, with keys ``structure`` (text in the requested format),
                ``confidences`` (parsed ``_confidences.json``), ``summary`` (parsed
                ``_summary_confidences.json``), and ``ranking_score``, the unrounded score from
                :func:`_ranking_scores`, or ``None`` on ``cf-af2`` and ``cf-ef2``, whose trimmed
                summaries carry no score and whose toolkits rank on their own metrics. Callers
                rank samples on ``ranking_score``, never on the summary's copy of it, since
                ``cf-af3`` always ranks by AlphaFold 3's score regardless of model.
        """
        with tempfile.TemporaryDirectory(prefix="colabfold-job-") as tmp:
            job_path = Path(tmp) / "job.json"
            job_path.write_text(json.dumps(job))
            out = Path(tmp) / f"{_STEM}{suffix}"
            argv = [
                self.binary,
                f"--server={self.dir}",
                f"--job={job_path}",
                *_file_flags(self.files),
                *_written_input_flags(Path(tmp), input_files or {}),
                *flags,
                f"--out={out}",
            ]
            env = {**os.environ, **_file_env(self.files)}
            with subprocess.Popen(  # noqa: S603
                argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", env=env
            ) as client:
                while True:
                    try:
                        output, _ = client.communicate(timeout=0.2)
                        break
                    except subprocess.TimeoutExpired:
                        # Reaps a server that died, which the client otherwise waits on forever.
                        _ = self.exit_status
            if client.returncode != 0:
                message = f"{self.name} fold failed with status {client.returncode}:\n{output.strip()[-4000:]}"
                if (status := self.exit_status) is not None:
                    killed = " (killed, often out of memory)" if status == -signal.SIGKILL else ""
                    message += (
                        f"\nThe {self.name} server exited with status {status}{killed}. "
                        f"Its last output:\n{self._last_output()}"
                    )
                raise RuntimeError(message)
            # With several samples or seeds cf-af3 writes one set of files for each, plus its own pick of them.
            stems = sorted(
                (path.name.removesuffix(suffix) for path in Path(tmp).glob(f"{_STEM}_*sample*{suffix}")),
                key=lambda stem: [int(number) for number in re.findall(r"\d+", stem)],
            ) or [_STEM]
            samples = [
                {
                    "structure": (Path(tmp) / f"{stem}{suffix}").read_text(),
                    "confidences": json.loads((Path(tmp) / f"{stem}_confidences.json").read_text()),
                    "summary": json.loads((Path(tmp) / f"{stem}_summary_confidences.json").read_text()),
                }
                for stem in stems
            ]
            # cf-af2 and cf-ef2 write a trimmed summary with no score, leaving those samples unscored.
            rounded = [_summary_score(sample["summary"]) for sample in samples]
            for sample, score in zip(samples, _ranking_scores(Path(tmp), rounded), strict=True):
                sample["ranking_score"] = score
            return samples

    def stop(self) -> None:
        """Stop the server and remove its directory."""
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                # Inside PersistentWorker.stop()'s SIGTERM grace, so the removal below still runs.
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        shutil.rmtree(self.dir, ignore_errors=True)


_server: _Server | None = None


def fold(
    job: dict[str, Any],
    *,
    toolkit: str,
    binary: str,
    model: str,
    device: str,
    server_flags: tuple[str, ...] = (),
    flags: list[str] | None = None,
    suffix: str = ".cif",
    input_files: Mapping[str, Sequence[str]] | None = None,
) -> list[dict[str, Any]]:
    """Fold a job on this worker's resident server, starting or restarting it as needed.

    One server runs per worker. Changing the toolkit, binary, model, device, or server flags
    restarts the server with the new configuration, and a server that has exited (e.g. from a
    crash or OOM kill) is restarted automatically.

    Args:
        job (dict[str, Any]): AlphaFold 3 input job payload.
        toolkit (str): Toolkit name; its weights directory stores colabfold's files.
        binary (str): Binary name (``cf-af3``, ``cf-af2``, ``cf-ef2``, or ``cf-rfd4p``).
        model (str): Value for ``--model=`` (e.g. ``"boltz2"``).
        device (str): Target device (e.g. ``"cuda:0"`` or ``"mps:0"``).
        server_flags (tuple[str, ...]): Flags passed when starting the server (e.g. accepting model terms).
        flags (list[str] | None): Per-fold CLI flags.
        suffix (str): Output file extension; use ``".pdb"`` for ports that do not write mmCIF.
        input_files (Mapping[str, Sequence[str]] | None): Alignments read from files, keyed by flag name.

    Returns:
        list[dict[str, Any]]: Sample dicts, each with ``structure``, ``confidences``, ``summary``,
            and ``ranking_score``, which is ``None`` on a binary whose summary carries no score.
    """
    global _server  # noqa: PLW0603 -- one server per worker process
    signature = (toolkit, binary, model, device, tuple(server_flags))
    if _server is not None and (status := _server.exit_status) is not None:
        logger.warning("%s server exited with status %s; restarting it", binary, status)
        stop()
    if _server is not None and _server.signature != signature:
        stop()
    if _server is None:
        _stop_on_sigterm()  # before the start, which may spend minutes downloading weights
        _server = _Server(toolkit, binary, model, device, tuple(server_flags))
    logger.debug("%s --model=%s fold flags: %s", binary, model, " ".join(flags or []))
    return _server.fold(job, flags or [], suffix=suffix, input_files=input_files)


def _exit_on_sigterm(signum: int, _frame: object) -> None:
    """Convert SIGTERM into SystemExit so ``atexit`` stops the server and cleans up its directory."""
    raise SystemExit(128 + signum)


def _stop_on_sigterm() -> None:
    """Install a SIGTERM handler that triggers ``atexit`` cleanup unless the worker already handles it."""
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _exit_on_sigterm)


def stop() -> None:
    """Stop this worker's resident server, if one is running."""
    global _server  # noqa: PLW0603 -- one server per worker process
    if _server is not None:
        _server.stop()
        _server = None


def to_device(device: str) -> dict[str, Any]:
    """Stop the server when DeviceManager moves this worker off its device; the next fold restarts it.

    Moving to ``cpu`` (eviction) or another GPU frees the old device immediately so memory is
    released as soon as DeviceManager marks it free.

    Args:
        device (str): Target device for the worker.

    Returns:
        dict[str, Any]: ``to_device`` response for DeviceManager.
    """
    if _server is not None and _server.signature[3] != device:
        stop()
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report to DeviceManager that device memory is held by the external server process.

    Returns:
        dict[str, Any]: ``get_memory_stats`` response for DeviceManager.
    """
    return {"available": False, "framework": "colabfold", "reason": "the cf-* server holds the device memory"}


atexit.register(stop)
