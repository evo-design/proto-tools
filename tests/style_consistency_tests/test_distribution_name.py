"""Every lookup of this package's installed metadata names the distribution in ``pyproject.toml``.

The import name (``proto_tools``) and the distribution name (``proto-bio``) differ, and a lookup
by the wrong name fails quietly: ``base_images`` treats ``PackageNotFoundError`` as "no
requirements", which builds remote images without any dependencies.
"""

from __future__ import annotations

import ast
from pathlib import Path

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # requires-python allows 3.10, where tomllib does not exist
    import tomli as tomllib  # type: ignore[no-redef]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_METADATA_LOOKUPS = {"version", "requires", "distribution", "metadata", "files"}


def _lookups() -> list[tuple[str, int, str]]:
    """Return each metadata lookup of a ``proto*`` distribution in the package: file, line, name."""
    found = []
    for path in sorted((_REPO_ROOT / "proto_tools").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Call) and node.args):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            first = node.args[0]
            if (
                name.lstrip("_") in _METADATA_LOOKUPS
                and isinstance(first, ast.Constant)
                and isinstance(first.value, str)
                and first.value.startswith("proto")
            ):
                found.append((str(path.relative_to(_REPO_ROOT)), node.lineno, first.value))
    return found


def test_metadata_lookups_use_the_distribution_name() -> None:
    distribution = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]["name"]
    lookups = _lookups()
    assert len(lookups) >= 2, f"expected the version and requirements lookups, found {lookups}"
    wrong = [f"{path}:{line} looks up {name!r}" for path, line, name in lookups if name != distribution]
    assert not wrong, f"metadata lookups must name {distribution!r}:\n" + "\n".join(wrong)
