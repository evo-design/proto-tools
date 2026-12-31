"""Tests for the per-toolkit, per-backend platforms.yaml files."""

from pathlib import Path

import pytest

from proto_tools.utils.platforms import KNOWN_PLATFORMS, PLATFORMS_FILE, parse_platforms
from tests.style_consistency_tests.helpers import toolkit_backend_folders

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "proto_tools"

_FOLDERS = toolkit_backend_folders(_PACKAGE_ROOT / "tools")

_FILES = [folder / PLATFORMS_FILE for folder in _FOLDERS if (folder / PLATFORMS_FILE).is_file()]


@pytest.mark.parametrize("path", _FILES, ids=[str(p.relative_to(_PACKAGE_ROOT)) for p in _FILES])
def test_platforms_file_lists_known_keys(path: Path) -> None:
    platforms = parse_platforms(path.read_text())
    keys = {*platforms.verified, *platforms.incompatible}
    assert keys, f"{path} lists no platforms; delete it to mean linux-x86_64 only"
    assert keys <= KNOWN_PLATFORMS, f"{path}: unknown keys {sorted(keys - KNOWN_PLATFORMS)}"


def test_every_platforms_file_sits_in_a_toolkit_backend_folder() -> None:
    misplaced = [
        str(path.relative_to(_PACKAGE_ROOT))
        for path in _PACKAGE_ROOT.rglob(PLATFORMS_FILE)
        if path.parent not in _FOLDERS
        or not ((path.parent / "setup.sh").is_file() or (path.parent / "shared_env.txt").is_file())
    ]
    assert not misplaced, (
        "platforms.yaml belongs in a toolkit's backend folder (standalone/ or standalone_<backend>/), "
        f"never a shared env; move these: {misplaced}"
    )
