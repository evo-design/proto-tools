"""Tests for the backend folders in toolkit directories."""

import subprocess
import sys
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # requires-python allows 3.10, where tomllib does not exist
    import tomli as tomllib  # type: ignore[no-redef]
from coverage.files import GlobMatcher

from tests.style_consistency_tests.helpers import backend_folder_names

_TOOLS_DIR = Path(__file__).resolve().parents[2] / "proto_tools" / "tools"


def test_every_backend_folder_names_a_registered_backend() -> None:
    """A ``standalone_<name>/`` folder is a backend's folder, so ``<name>`` must be a registered backend."""
    names = backend_folder_names()
    unknown = sorted(
        str(path.relative_to(_TOOLS_DIR))
        for path in _TOOLS_DIR.glob("*/*/standalone_*")
        if path.is_dir() and path.name not in names
    )
    assert not unknown, (
        f"These folders name no registered backend, so nothing runs them: {unknown}. "
        f"Rename each to one of {sorted(names)}, or register its backend."
    )


_REPO = _TOOLS_DIR.parents[1]
_HELPERS_SOURCE = _REPO / "proto_tools" / "utils" / "standalone_helpers_source" / "standalone_helpers" / "device.py"
# Worker code that the lint rules for standalone/ allow: a print, and a subprocess without check
_WORKER_CODE = '"""A worker."""\n\nimport subprocess\n\nprint("ready")\nsubprocess.run(["ls"])\n'


def _ruff_violations(path: Path) -> str:
    """Return ruff's findings for ``_WORKER_CODE`` linted as if it lived at ``path``."""
    ruff = Path(sys.executable).with_name("ruff")
    result = subprocess.run(
        [str(ruff), "check", "--output-format", "concise", "--stdin-filename", str(path), "-"],
        input=_WORKER_CODE,
        capture_output=True,
        text=True,
        cwd=_REPO,
        check=False,
    )
    assert result.returncode in (0, 1), result.stderr
    return result.stdout.strip() if result.returncode == 1 else ""


def test_a_backend_folder_is_linted_like_standalone() -> None:
    """Worker code in ``standalone_<backend>/`` gets the same rule exemptions as in ``standalone/``."""
    toolkit = _TOOLS_DIR / "testing" / "mock_mps_tool"
    assert _ruff_violations(toolkit / "standalone" / "worker.py") == ""
    assert _ruff_violations(toolkit / "standalone_mock_metal" / "worker.py") == ""
    assert _ruff_violations(_HELPERS_SOURCE) != ""


def test_a_backend_folder_is_left_out_of_coverage_like_standalone() -> None:
    """Coverage omits ``standalone_<backend>/`` as it does ``standalone/``, and never the published helpers."""
    omit = tomllib.loads((_REPO / "pyproject.toml").read_text())["tool"]["coverage"]["run"]["omit"]
    matcher = GlobMatcher([str(_REPO / pattern) if not pattern.startswith("*") else pattern for pattern in omit])
    toolkit = _TOOLS_DIR / "testing" / "mock_mps_tool"
    assert matcher.match(str(toolkit / "standalone" / "inference.py"))
    assert matcher.match(str(toolkit / "standalone_mock_metal" / "inference.py"))
    assert not matcher.match(str(_HELPERS_SOURCE))
