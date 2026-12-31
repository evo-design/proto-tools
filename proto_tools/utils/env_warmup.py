"""proto_tools/utils/env_warmup.py.

Pre-read a tool environment's shared libraries when page faults on its filesystem are slow.

``import torch`` memory-maps the environment's ``.so`` files, which can take minutes on a
filesystem with slow page faults. The residency probe and warm-up logic live in the shared
``page_cache`` helper (also used by workers to warm model checkpoints). This module selects the
environment's large shared libraries and caches that list per build inside the environment, so
processes that skip warm-up only pay for one small file read and the probe. Callers warm under
the environment's build lock so concurrent startups warm the cache once.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

from proto_tools.utils.standalone_helpers_source.standalone_helpers.page_cache import (
    DEFAULT_BUDGET_SECONDS,
    MIN_INTERESTING_BYTES,
    warm_files,
)

logger = logging.getLogger(__name__)

#: The env's large libraries, listed once per build: the fingerprint, then paths relative to the env.
_LIBRARY_LIST = "warm_libraries.txt"


def _scan_libraries(env_path: Path, deadline: float) -> list[Path] | None:
    """Find large shared libraries to pre-read, largest first, or return ``None`` on timeout.

    Walks ``lib/``, which holds both ``site-packages`` and the libraries a conda env installs
    beside it. Symlinks are skipped, to files (``libfoo.so -> libfoo.so.1``, whose target is
    found on its own) and to directories (conda's ``lib/python3.1 -> python3.12``), so no
    library is read twice.
    """
    found: list[tuple[int, Path]] = []
    for directory, _, names in os.walk(env_path / "lib"):
        if time.monotonic() > deadline:
            return None
        for name in names:
            if ".so" not in name:
                continue
            path = Path(directory) / name
            try:
                stat = path.lstat()
            except OSError:
                continue
            if not path.is_symlink() and stat.st_size >= MIN_INTERESTING_BYTES:
                found.append((stat.st_size, path))
    return [path for _, path in sorted(found, reverse=True)]


def _large_shared_libraries(env_path: Path, fingerprint: str, deadline: float) -> list[Path]:
    """Return large libraries to pre-read, reusing the saved list if it is still current.

    The list is written on first use and reused while ``fingerprint`` matches and every library
    on it still exists, so the walk is paid once per build rather than once per process. An env
    that cannot be written to, such as a team's read-only one, is walked every time instead.
    """
    listing = env_path / _LIBRARY_LIST
    try:
        header, *rows = listing.read_text().splitlines()
        listed = [env_path / row for row in rows]
        if header == fingerprint and all(path.is_file() for path in listed):
            return listed
    except (OSError, ValueError):
        pass
    libraries = _scan_libraries(env_path, deadline)
    if libraries is None:
        return []
    staged = listing.with_name(f".{_LIBRARY_LIST}.{os.getpid()}")
    try:
        staged.write_text("\n".join([fingerprint, *(str(path.relative_to(env_path)) for path in libraries)]))
        staged.replace(listing)
    except OSError as error:
        logger.debug("env warm-up: could not record the library list in %s: %s", env_path, error)
        staged.unlink(missing_ok=True)
    return libraries


def warm_environment(
    env_path: Path,
    fingerprint: str,
    *,
    budget_seconds: float = DEFAULT_BUDGET_SECONDS,
) -> int:
    """Pre-read large shared libraries into the page cache and return the bytes read.

    Skips warm-up and returns ``0`` when the libraries are already mostly resident or page faults
    are fast (see ``page_cache.warm_files``). Failures are caught so warm-up never breaks a run.

    Args:
        env_path (Path): Tool environment directory to warm.
        fingerprint (str): Build identifier used to invalidate the cached library list on rebuilds.
        budget_seconds (float): Maximum time in seconds to spend listing and reading libraries.

    Returns:
        int: Bytes read into the page cache, or ``0`` if warm-up was skipped or failed.
    """
    try:
        deadline = time.monotonic() + budget_seconds
        libraries = _large_shared_libraries(env_path, fingerprint, deadline)
        return warm_files(libraries, f"{env_path.name}'s shared libraries", deadline)
    except Exception as error:  # an optimization must never break a run
        logger.debug("env warm-up: skipped after an unexpected error: %s", error)
        return 0
