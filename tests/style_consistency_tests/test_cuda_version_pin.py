"""Consistency check for ``cuda-version`` pinning in standalone setup scripts."""

from __future__ import annotations

import re
from pathlib import Path

from tests.style_consistency_tests.helpers import toolkit_backend_folders

_PROTO_TOOLS_DIR = Path(__file__).resolve().parent.parent.parent / "proto_tools"


def _discover_setup_scripts() -> list[Path]:
    """Find every ``setup.sh`` in a toolkit's backend folder or a shared env."""
    scripts = [
        d / "setup.sh" for d in toolkit_backend_folders(_PROTO_TOOLS_DIR / "tools") if (d / "setup.sh").is_file()
    ]
    scripts.extend((_PROTO_TOOLS_DIR / "shared_envs").rglob("setup.sh"))
    return sorted(scripts)


def test_cuda_toolkit_install_pins_cuda_version() -> None:
    """A conda command installing ``cuda-toolkit=`` must also pin ``cuda-version=``."""
    unpinned = [
        f"{script.relative_to(_PROTO_TOOLS_DIR)}: {line.strip()}"
        for script in _discover_setup_scripts()
        # Join backslash-continued lines so a multi-line command reads as one.
        for line in re.sub(r"\\\n\s*", " ", script.read_text()).splitlines()
        if not line.lstrip().startswith("#") and "cuda-toolkit=" in line and "cuda-version=" not in line
    ]
    assert not unpinned, (
        "These install cuda-toolkit without pinning cuda-version, so sub-packages can resolve to a newer CUDA "
        'generation than the toolkit. Add "cuda-version=<same constraint>" to the same command:\n  '
        + "\n  ".join(unpinned)
    )
