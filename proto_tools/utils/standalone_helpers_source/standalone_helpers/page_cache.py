"""Pre-read files into the page cache when page faults on their filesystem are slow.

``import torch`` memory-maps an environment's ``.so`` files, and ``from_pretrained`` memory-maps
safetensors checkpoints, rather than reading them, so the bytes arrive as page faults. On a
network filesystem a fault can cost a round trip, and a few GB of environment or checkpoint then
takes minutes to load. A plain sequential read of the same files can be orders of magnitude
faster and fills the same page cache the faults would, so reading them first turns a long stall
into a short read. Where faults are already fast, that read costs about what the load would have
spent on them anyway. Two measurements decide whether a pre-read of an env's libraries is
useful. Checkpoints take only the first.

* Are the files already cached? :func:`_resident_fraction` asks the kernel with ``mincore``,
  which reads nothing. At ``_WARM_FRACTION`` or more of their bytes resident, warm-up stops
  there, so every process after the first on a node pays only this check. Below it, a re-read
  fetches only what is missing, because the resident pages come from memory.
* Is this filesystem slow to fault? :func:`_fault_throughput` times sequential page faults for
  at most ``_PROBE_SECONDS``, and only a throughput below ``_SLOW_FAULT_BYTES_PER_SECOND``
  triggers a read. It probes the file with the most uncached pages, not the largest, which
  another env sharing it by hardlink may have cached, and times that file's longest stretch
  of uncached pages. Reusing a window touched by an earlier probe would measure
  cached reads and incorrectly classify a cold file as fast.
* :func:`warm_weights` skips the probe and reads any checkpoint that is not already cached. A
  checkpoint load walks tensors in conversion order, not file order, so its page faults are
  effectively random, while the probe times sequential ones. Where readahead makes sequential
  faults fast, the probe reports a fast filesystem and the load still crawls, so for a
  checkpoint the measurement cannot be trusted. Where faults really are fast, the read costs
  about what the load would have spent on them.
* Reading is bounded by a wall-clock deadline and a concurrency cap, and failures are caught so
  an unsuccessful warm-up does not prevent a run.

Callers serialize warm-ups of the same files, so processes starting together on a node read
them once and the rest find them cached: the host warms an env under its build lock, and
:func:`warm_weights` takes a lock on the checkpoint itself.
"""

import ctypes
import fcntl
import mmap
import os
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .proto_logging import get_logger

logger = get_logger(__name__)

#: Only files at least this large are worth a sequential read; the handful of big libraries and
#: checkpoint shards are nearly all of the bytes, and opening hundreds of small files is overhead.
MIN_INTERESTING_BYTES = 16 * 2**20

#: Warm when page faults run slower than this. The slow network filesystems measured fall well
#: below it and the fast ones well above, so neither class sits near the line.
_SLOW_FAULT_BYTES_PER_SECOND = 32 * 2**20

#: Treat files as warm when at least this share of their bytes is resident.
_WARM_FRACTION = 0.9

#: How long the fault probe may take, and how much it may fault in.
_PROBE_SECONDS = 0.1
_PROBE_BYTES = 16 * 2**20

#: Stop after this budget so warm-up cannot delay startup indefinitely.
DEFAULT_BUDGET_SECONDS = 30.0

#: Limit parallel readers to keep the filesystem busy without excessive concurrent reads.
_READERS = 8

#: Read size per request. Large enough that the syscall overhead disappears.
_CHUNK_BYTES = 4 * 2**20

_WARM_ENV_VAR = "PROTO_WARM_ENV"


def _forced() -> bool | None:
    """Read the warm-up override, returning ``None`` to choose based on measurements."""
    raw = os.environ.get(_WARM_ENV_VAR, "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def _page_residency(path: Path) -> bytes | None:
    """Return one byte per file page, with the low bit set for cached pages.

    Ask the kernel with ``mincore`` without reading the file. Return ``None``
    outside Linux and macOS or when ``ctypes`` cannot reach libc.
    """
    size = path.stat().st_size
    if size == 0:
        return None
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    descriptor = os.open(path, os.O_RDONLY)
    try:
        address = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, descriptor, 0)
        if address is None or address == ctypes.c_void_p(-1).value:
            return None
        try:
            pages = (ctypes.c_ubyte * ((size + mmap.PAGESIZE - 1) // mmap.PAGESIZE))()
            return bytes(pages) if libc.mincore(address, size, pages) == 0 else None
        finally:
            libc.munmap(address, size)
    finally:
        os.close(descriptor)


def _residency(files: list[Path]) -> dict[Path, bytes] | None:
    """Read each file's page residency, returning ``None`` if any cannot be measured."""
    residency = {}
    for path in files:
        try:
            pages = _page_residency(path)
        except (OSError, AttributeError):
            pages = None
        if pages is None:
            return None
        residency[path] = pages
    return residency


def _resident_fraction(residency: dict[Path, bytes] | None) -> float:
    """Return the fraction of file pages in the page cache, or ``0.0`` if unknown."""
    if not residency:
        return 0.0
    resident = sum(page & 1 for pages in residency.values() for page in pages)
    return resident / sum(len(pages) for pages in residency.values())


def _probe_window(pages: bytes) -> tuple[int, int] | None:
    """Find the longest uncached page range, or return ``None`` if all pages are cached."""
    best: tuple[int, int] | None = None
    start = None
    for index, page in enumerate([*pages, 1]):
        if not page & 1:
            start = index if start is None else start
        elif start is not None:
            if best is None or index - start > best[1] - best[0]:
                best = (start, index)
            start = None
    return best


def _fault_throughput(path: Path, pages: bytes | None) -> float:
    """Bytes per second that sequential page faults on ``path`` deliver, over uncached pages.

    Starts at the longest run of ``pages`` not in the page cache, or at the file's middle where
    residency is unknown (``None``), and stops after ``_PROBE_BYTES``, the run's end, or
    ``_PROBE_SECONDS``, so a slow filesystem is recognised within that time rather than measured
    to completion.
    """
    window = _probe_window(pages) if pages is not None else None
    if pages is not None and window is None:
        return float("inf")  # every page is cached, so faults cost nothing
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as mapped:
        if window is None:
            start, end = len(mapped) // 2 // mmap.PAGESIZE * mmap.PAGESIZE, len(mapped)
        else:
            start, end = window[0] * mmap.PAGESIZE, min(len(mapped), window[1] * mmap.PAGESIZE)
        end = min(end, start + _PROBE_BYTES)
        offset = start
        began = time.perf_counter()
        while offset < end:
            mapped[offset]
            offset += mmap.PAGESIZE
            if time.perf_counter() - began > _PROBE_SECONDS:
                break
        elapsed = max(time.perf_counter() - began, 1e-9)
    return (offset - start) / elapsed


def _read_whole(path: Path, deadline: float) -> int:
    """Read into the page cache until ``deadline`` and return the bytes read."""
    total = 0
    try:
        with path.open("rb", buffering=0) as handle:
            while time.monotonic() < deadline:
                chunk = handle.read(_CHUNK_BYTES)
                if not chunk:
                    break
                total += len(chunk)
    except OSError as error:  # skip files that become unavailable during warm-up
        logger.debug("warm-up: could not read %s: %s", path, error)
    return total


def warm_files(files: list[Path], label: str, deadline: float, *, probe: bool = True) -> int:
    """Pre-read ``files`` into the page cache, where that is worth doing, and return the bytes read.

    Does nothing, and returns ``0``, when the files are already mostly in the page cache or,
    with ``probe``, page faults are fast. Set ``PROTO_WARM_ENV`` to ``1`` or ``0`` to force or
    skip warm-up without taking either measurement. Failures are caught and read nothing.

    Args:
        files (list[Path]): Large files to warm, largest first.
        label (str): Names what is being warmed in the log line.
        deadline (float): ``time.monotonic()`` value after which reading stops.
        probe (bool): Read only when sequential page faults measure slow. Pass ``False`` for
            files whose reader faults them in some other order, as a checkpoint load does.

    Returns:
        int: Bytes read into the page cache, or ``0`` when warm-up was skipped or failed.
    """
    try:
        forced = _forced()
        if forced is False or not files:
            return 0
        started = time.monotonic()
        if not forced:
            residency = _residency(files)
            resident = _resident_fraction(residency)
            if resident >= _WARM_FRACTION:
                logger.debug("warm-up: %.0f%% of %s is already cached, skipping", resident * 100, label)
                return 0
            if not probe:
                logger.info("Pre-reading %s", label)
            else:
                if residency is None:
                    probed, pages = files[0], None
                else:
                    probed = max(files, key=lambda path: sum(not page & 1 for page in residency[path]))
                    pages = residency[probed]
                # Measure uncached reads before paying for a full warm-up.
                throughput = _fault_throughput(probed, pages)
                if throughput >= _SLOW_FAULT_BYTES_PER_SECOND:
                    logger.debug("warm-up: page faults in %s run at %.0f MB/s, skipping", label, throughput / 2**20)
                    return 0
                logger.info("Pre-reading %s: page faults on its filesystem run at %.1f MB/s", label, throughput / 2**20)

        with ThreadPoolExecutor(max_workers=_READERS) as pool:
            total = sum(pool.map(lambda path: _read_whole(path, deadline), files))
        logger.debug(
            "warm-up: read %.1f GB of %d files of %s in %.1fs",
            total / 2**30,
            len(files),
            label,
            time.monotonic() - started,
        )
        return total
    except Exception as error:  # an optimization must never break a run
        logger.debug("warm-up: skipped %s after an unexpected error: %s", label, error)
        return 0


def _weight_files(paths: Iterable[str | os.PathLike[str]]) -> list[Path]:
    """List the large files under ``paths`` once each, largest first, following symlinks.

    A Hugging Face snapshot holds symlinks into ``blobs/``, so links are resolved to the files
    they name, and a file reached twice is read once.
    """
    found: dict[Path, int] = {}
    for root in map(Path, paths):
        candidates = [root] if root.is_file() else [path for path in root.rglob("*") if path.is_file()]
        for path in candidates:
            target = path.resolve()
            size = target.stat().st_size
            if size >= MIN_INTERESTING_BYTES:
                found[target] = size
    return sorted(found, key=found.__getitem__, reverse=True)


def _available_memory() -> int | None:
    """Return the kernel's estimate of memory available without swapping, or ``None`` if unknown."""
    try:
        with open("/proc/meminfo") as meminfo:
            for line in meminfo:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def warm_weights(*paths: str | os.PathLike[str], name: str, budget_seconds: float = DEFAULT_BUDGET_SECONDS) -> int:
    """Pre-read checkpoint files before a model memory-maps them, where that is worth doing.

    Call it just before the load, with the checkpoint files or the directories holding them,
    such as a Hugging Face snapshot. Workers starting together take turns on a lock on the
    largest file, so the first reads the checkpoint and the rest find it cached. Checkpoints
    larger than the memory available are skipped, since a pre-read would evict itself. See the
    module docstring for when a pre-read runs. Never raises.

    Args:
        *paths (str | os.PathLike[str]): Checkpoint files, or directories searched for them.
        name (str): The checkpoint's name, for the log line. A path says little: a Hugging Face
            snapshot resolves its files into a ``blobs`` directory named after no model.
        budget_seconds (float): Stop reading after this long, lock wait included.

    Returns:
        int: Bytes read into the page cache, or ``0`` when warm-up was skipped or failed.
    """
    try:
        deadline = time.monotonic() + budget_seconds
        files = _weight_files(paths)
        if not files:
            return 0
        label = f"the {name} weights"
        available = _available_memory()
        total_bytes = sum(path.stat().st_size for path in files)
        if available is not None and total_bytes > available:
            logger.debug("warm-up: %s (%.1f GB) exceed available memory, skipping", label, total_bytes / 2**30)
            return 0
        with files[0].open("rb") as lock_handle:
            while True:
                try:
                    fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:  # another worker is warming these files
                    if time.monotonic() >= deadline:
                        return 0
                    time.sleep(0.2)
                except OSError as error:  # some network filesystems refuse flock; warm without it
                    logger.debug("warm-up: could not lock %s: %s", files[0], error)
                    break
            return warm_files(files, label, deadline, probe=False)
    except Exception as error:  # an optimization must never break a run
        logger.debug("warm-up: skipped the weights after an unexpected error: %s", error)
        return 0
