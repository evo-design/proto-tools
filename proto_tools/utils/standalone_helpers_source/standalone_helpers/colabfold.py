"""Run folds on a resident colabfold server, for ``standalone_colabfold/`` worker scripts.

The shared ``colabfold`` env installs a colabfold-binaries release as ``<site-packages>/colabfold_binaries/``
(``bin/cf-af3`` and its siblings, ``manifest.json``): the CUDA build on Linux, the Metal build on Apple
silicon. A ``cf-*`` binary started with ``--serve=<dir>`` keeps one model loaded on one device; each
``--server=<dir>`` call is then a warm fold, byte-identical to a cold one. :func:`fold` starts that
server on first use, restarts it when it has exited or the toolkit, model, flags or device change, and
stops it when the worker exits (SIGTERM included) or is moved off its device. The server's output goes
to the worker's log at debug level, not to a file.

Each toolkit keeps every file colabfold writes in its own folder,
``<require_weights_dir(toolkit)>/colabfold/``, never under ``$HOME``:

- the weights, and their decompressed copies beside them (``--weights-dir``);
- ``ccd/``, the chemical components fetched from the RCSB (``--ccd-dir``);
- ``cache/``, Metal's per-port GEMM list (``XDG_CACHE_HOME``);
- ``cuda-cache/``, the driver's JIT cache (``CUDA_CACHE_PATH``).

Server starts take turns on a lock in that folder, so workers starting together on a fresh cache
download and unpack the weights once. ``standalone_colabfold/`` scripts re-export :func:`to_device`
and :func:`get_memory_stats` for the DeviceManager.
"""

from __future__ import annotations

import atexit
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

# A server's output is logged up to this many lines, so a chatty one cannot fill the worker's log.
_MAX_LOGGED_LINES = 200


def install_root() -> Path:
    """Return the installed release, ``<site-packages>/colabfold_binaries``.

    Returns:
        Path: The directory holding ``bin/`` and ``manifest.json``.

    Raises:
        RuntimeError: If colabfold-binaries is not installed in this env.
    """
    root = Path(sysconfig.get_paths()["purelib"]) / "colabfold_binaries"
    if not (root / "manifest.json").is_file():
        raise RuntimeError(f"colabfold-binaries is not installed at {root}; rebuild the colabfold env")
    return root


def manifest() -> dict[str, Any]:
    """Return the installed release's ``manifest.json`` (version, variant, platform, pinned commits).

    Returns:
        dict[str, Any]: The manifest.
    """
    release: dict[str, Any] = json.loads((install_root() / "manifest.json").read_text())
    return release


def files_dir(toolkit: str) -> Path:
    """Return the folder holding everything colabfold writes for ``toolkit``.

    Args:
        toolkit (str): The toolkit whose weights folder holds it, e.g. ``boltz2``.

    Returns:
        Path: ``<require_weights_dir(toolkit)>/colabfold``.
    """
    return Path(require_weights_dir(toolkit)) / "colabfold"


def _file_flags(files: Path) -> list[str]:
    """Return the flags that keep a ``cf-*`` call's weights and CCD components in ``files``."""
    return [f"--weights-dir={files}", f"--ccd-dir={files / 'ccd'}"]


def _written_input_flags(tmp: Path, input_files: Mapping[str, Sequence[str]]) -> list[str]:
    """Write each flag's input files into ``tmp`` and return the flags naming them.

    A port that reads alignments from files rather than from the job takes one path per chain copy,
    comma-joined (``--a3m=a.a3m,b.a3m``), so the order given here is the order of the job's chains.

    Args:
        tmp (Path): The fold's temporary directory, which outlives the call.
        input_files (Mapping[str, Sequence[str]]): Flag name without dashes, e.g. ``"a3m"``, to the
            contents of its files.

    Returns:
        list[str]: One ``--<flag>=<path>[,<path>...]`` for each flag with files.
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
    """Return the variables that keep a ``cf-*`` call's caches in ``files``."""
    return {"XDG_CACHE_HOME": str(files / "cache"), "CUDA_CACHE_PATH": str(files / "cuda-cache")}


class _Server:
    """One ``cf-*`` binary serving one model on one device."""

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
        """Log the server's output, keep its last lines, and note when it says it is serving."""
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
        """Return the server's last lines, complete once it has exited."""
        if self._reader is not None and self.exit_status is not None:
            self._reader.join(timeout=5)
        return "\n".join(self._tail)

    @property
    def exit_status(self) -> int | None:
        """The server's exit status, or None while it runs."""
        return None if self.process is None else self.process.poll()

    def _wait_until_serving(self, process: subprocess.Popen[str]) -> None:
        """Block until the server prints its ready line; first use also downloads the weights."""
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
        """Fold one job on the server and return its outputs.

        The client featurises the job in its own process, so it takes the same file flags and
        variables as the server.

        Args:
            job (dict[str, Any]): An AlphaFold 3 input job.
            flags (list[str]): Per-fold flags, e.g. ``--seed=7`` or ``--save-pde``.
            suffix (str): The output's extension, which decides the format a port writes. Only
                ``cf-af3`` writes mmCIF on every build: ``cf-af2`` and ``cf-ef2`` write PDB alone on
                Apple silicon, so both take ``".pdb"`` on every build rather than one format a build.
            input_files (Mapping[str, Sequence[str]] | None): Alignments a port reads from files
                rather than from the job, by flag name, written into the fold's temporary directory.

        Returns:
            list[dict[str, Any]]: Every sample of the fold (``--samples`` for each seed), ordered by seed
                then sample number, each with
                ``structure`` (the text ``suffix`` asked for), ``confidences`` and ``summary`` (the parsed
                ``_confidences.json`` / ``_summary_confidences.json``). Ranking them is the caller's,
                since ``cf-af3`` ranks by AlphaFold 3's score whatever the model.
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
            return [
                {
                    "structure": (Path(tmp) / f"{stem}{suffix}").read_text(),
                    "confidences": json.loads((Path(tmp) / f"{stem}_confidences.json").read_text()),
                    "summary": json.loads((Path(tmp) / f"{stem}_summary_confidences.json").read_text()),
                }
                for stem in stems
            ]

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

    One server runs per worker. A call naming a different toolkit, binary, model, device or server
    flags stops it and starts the one asked for, and a server that has exited (a crash, or an OOM
    kill) is started again.

    Args:
        job (dict[str, Any]): An AlphaFold 3 input job.
        toolkit (str): The toolkit folding, whose weights folder holds colabfold's files.
        binary (str): ``cf-af3``, ``cf-af2``, ``cf-ef2`` or ``cf-rfd4p``.
        model (str): The ``--model=`` value, e.g. ``boltz2``.
        device (str): The device, e.g. ``cuda:0`` or ``mps:0``.
        server_flags (tuple[str, ...]): Flags the server starts with, e.g. accepting model terms.
        flags (list[str] | None): Per-fold flags.
        suffix (str): The output's extension; ``".pdb"`` for a port that writes no mmCIF.
        input_files (Mapping[str, Sequence[str]] | None): Alignments read from files, by flag name.

    Returns:
        list[dict[str, Any]]: The fold's samples, each with ``structure``, ``confidences`` and ``summary``.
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
    """Turn SIGTERM into a normal exit, so ``atexit`` stops the server and removes its files."""
    raise SystemExit(128 + signum)


def _stop_on_sigterm() -> None:
    """Make SIGTERM, which stops a worker, run ``atexit``, unless the worker handles SIGTERM itself."""
    if threading.current_thread() is threading.main_thread() and signal.getsignal(signal.SIGTERM) is signal.SIG_DFL:
        signal.signal(signal.SIGTERM, _exit_on_sigterm)


def stop() -> None:
    """Stop this worker's server, if one is running."""
    global _server  # noqa: PLW0603 -- one server per worker process
    if _server is not None:
        _server.stop()
        _server = None


def to_device(device: str) -> dict[str, Any]:
    """Stop the server when the DeviceManager moves this worker off its device; the next fold restarts it.

    A move to ``cpu`` (eviction) or another GPU frees the old one at once, when the DeviceManager
    already counts it as free.

    Args:
        device (str): The device the worker is moved to.

    Returns:
        dict[str, Any]: The DeviceManager's ``to_device`` reply.
    """
    if _server is not None and _server.signature[3] != device:
        stop()
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report that the server's memory is held outside this process, for the DeviceManager.

    Returns:
        dict[str, Any]: The DeviceManager's ``get_memory_stats`` reply.
    """
    return {"available": False, "framework": "colabfold", "reason": "the cf-* server holds the device memory"}


atexit.register(stop)
