"""The list of shipped paths in ``scripts/pypi_paths.py`` must cover everything the package ships.

That list decides whether a merge publishes a release, and the pull request label reports the same
decision in advance. A file shipped from a path the list does not name would change the package
without a release, so every file in a built wheel has to map back to it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.pypi_paths import NOT_RELEASED, RELEASED, matches, releases

try:  # Python 3.11+
    import tomllib
except ModuleNotFoundError:  # requires-python allows 3.10, where tomllib does not exist
    import tomli as tomllib  # type: ignore[no-redef]

_REPO_ROOT = Path(__file__).resolve().parents[2]
_LISTED = RELEASED + NOT_RELEASED


def test_every_file_in_the_wheel_comes_from_a_listed_path(wheel_contents: set[str]) -> None:
    """A new top-level package or data file outside the list must be added to it, or excluded."""
    unlisted = []
    for name in sorted(wheel_contents):
        top, _, rest = name.partition("/")
        if top.endswith(".dist-info"):
            # Generated metadata, apart from the license files copied in from the repository.
            if rest.startswith("licenses/") and not matches(rest.removeprefix("licenses/"), _LISTED):
                unlisted.append(name)
            continue
        if not matches(name, _LISTED):
            unlisted.append(name)
    assert not unlisted, f"the wheel ships files scripts/pypi_paths.py does not list: {unlisted}"


def test_the_project_readme_is_listed() -> None:
    """The readme becomes the PyPI description, so it ships even though it is not in the wheel's tree."""
    readme = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]["readme"]
    assert matches(readme, _LISTED)


@pytest.mark.parametrize(
    ("paths", "expected"),
    [
        (["proto_tools/tools/structure_prediction/esmfold/esmfold.py"], True),
        (["proto_tools/tools/structure_prediction/esmfold/README.md"], True),
        (["pyproject.toml"], True),
        (["LICENSE"], True),
        (["README.md"], False),
        (["notes/versioning.md", "tests/conftest.py", ".github/workflows/unit-tests.yml"], False),
        (["README.md", "proto_tools/cli.py"], True),
        ([], False),
    ],
    ids=["tool-code", "tool-docs", "pyproject", "license", "readme-only", "repo-only", "readme-and-code", "empty"],
)
def test_which_changes_publish(paths: list[str], expected: bool) -> None:
    assert releases(paths) is expected


def test_a_directory_entry_only_matches_paths_inside_it() -> None:
    assert not matches("proto_tools_extra/module.py", ("proto_tools/",))
    assert not matches("pyproject.toml.bak", ("pyproject.toml",))
