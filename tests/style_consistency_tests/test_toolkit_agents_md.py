"""tests/style_consistency_tests/test_toolkit_agents_md.py."""

from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path

import pytest
import yaml

from proto_tools.backends import REFERENCE
from proto_tools.tools.tool_registry import ToolRegistry

_OPTIONAL_H2 = ("Toolkit Notes", "Backend Differences")

_KEYS: dict[Path, list[str]] = defaultdict(list)
_BACKENDS: dict[Path, set[str]] = defaultdict(set)
for _spec in ToolRegistry.list_all():
    if _spec.category != "testing":
        _KEYS[_spec.toolkit_dir].append(_spec.key)
        _BACKENDS[_spec.toolkit_dir].update(_spec.config_model.supported_backend_devices)
_TOOLKITS = sorted(_KEYS)
_IDS = [f"{path.parent.name}/{path.name}" for path in _TOOLKITS]


def _h2_body(text: str, heading: str) -> str:
    """Return the body of an H2 section, or an empty string without one."""
    match = re.search(rf"^## {re.escape(heading)}\s*\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return match.group(1).strip() if match else ""


def _tool_h3s(tools_body: str) -> dict[str, tuple[str, str]]:
    """Map each tool key in a ``## Tools`` body to its H3 heading and the text under it, up to the next H3 or H4."""
    blocks = re.split(r"^### ", tools_body, flags=re.MULTILINE)[1:]
    entries = {}
    for block in blocks:
        heading, _, body = block.partition("\n")
        key = re.search(r"`([^`]+)`", heading)
        entries[key.group(1) if key else heading] = (
            heading.strip(),
            re.split(r"^#### ", body, flags=re.MULTILINE)[0].strip(),
        )
    return entries


@pytest.mark.parametrize("toolkit_dir", _TOOLKITS, ids=_IDS)
def test_agents_md_has_toolkit_notes_and_tips_for_every_tool(toolkit_dir: Path) -> None:
    """AGENTS.md has the README's title, optional notes sections, then ``## Tools`` with tips for every tool.

    ``## Toolkit Notes`` comes first when present. ``## Backend Differences`` follows it, only in a toolkit
    with a backend besides the reference. Each tool's H3 matches its README heading, so ``get_tool_docs``
    attaches the tips to the right tool.
    """
    path = toolkit_dir / "AGENTS.md"
    assert path.is_file(), f"{toolkit_dir.name} has no AGENTS.md for its usage tips and toolkit notes"
    text = path.read_text()
    readme = (toolkit_dir / "README.md").read_text()

    assert re.findall(r"^# (.+)$", text, re.MULTILINE)[:1] == re.findall(r"^# (.+)$", readme, re.MULTILINE)[:1], (
        f"{toolkit_dir.name}/AGENTS.md must open with the README's H1"
    )
    h2 = re.findall(r"^## (.+)$", text, re.MULTILINE)
    optional = [heading for heading in _OPTIONAL_H2 if heading in h2]
    assert h2 == [*optional, "Tools"], (
        f"{toolkit_dir.name}/AGENTS.md must have '## Tools' last, after any of {_OPTIONAL_H2} in that order, "
        "and nothing else"
    )
    for heading in optional:
        assert _h2_body(text, heading), (
            f"{toolkit_dir.name}/AGENTS.md has an empty '## {heading}'; drop the section instead"
        )
    assert "Backend Differences" not in h2 or _BACKENDS[toolkit_dir] - {REFERENCE}, (
        f"{toolkit_dir.name}/AGENTS.md has '## Backend Differences' but its tools run on the reference backend only"
    )

    tips = _tool_h3s(_h2_body(text, "Tools"))
    readme_h3s = _tool_h3s(_h2_body(readme, "Tools"))
    assert sorted(tips) == sorted(_KEYS[toolkit_dir]), (
        f"{toolkit_dir.name}/AGENTS.md '## Tools' must have one H3 per registered tool: "
        f"expected {sorted(_KEYS[toolkit_dir])}, got {sorted(tips)}"
    )
    for key, (heading, body) in tips.items():
        assert body, f"{toolkit_dir.name}/AGENTS.md has no usage tips for `{key}`"
        assert heading == readme_h3s[key][0], (
            f"{toolkit_dir.name}/AGENTS.md heading '{heading}' must match the README's '{readme_h3s[key][0]}'"
        )


@pytest.mark.parametrize("toolkit_dir", _TOOLKITS, ids=_IDS)
def test_claude_md_links_to_agents_md(toolkit_dir: Path) -> None:
    """CLAUDE.md is a relative symlink to AGENTS.md, so both agents read one file."""
    link = toolkit_dir / "CLAUDE.md"
    assert link.is_symlink() and os.readlink(link) == "AGENTS.md", (
        f"{toolkit_dir.name}/CLAUDE.md must be a symlink to AGENTS.md (ln -s AGENTS.md CLAUDE.md)"
    )


def _weights_access(toolkit_dir: Path) -> str | None:
    """Return the ``weights.access`` a toolkit's ``license.yaml`` declares, if any."""
    license_path = toolkit_dir / "license.yaml"
    weights = yaml.safe_load(license_path.read_text()).get("weights") if license_path.exists() else None
    return weights.get("access") if isinstance(weights, dict) else None


_GATED = [path for path in _TOOLKITS if _weights_access(path)]


@pytest.mark.parametrize("toolkit_dir", _GATED, ids=[f"{path.parent.name}/{path.name}" for path in _GATED])
def test_gated_weights_noted_in_toolkit_notes(toolkit_dir: Path) -> None:
    """A toolkit whose ``license.yaml`` declares ``weights.access`` says the weights are gated in its Toolkit Notes.

    Agents get the Toolkit Notes from ``get_tool_docs``, so the restriction must be there too, not only in the
    README's License callout.
    """
    notes = _h2_body((toolkit_dir / "AGENTS.md").read_text(), "Toolkit Notes")
    assert "gated" in notes.lower(), (
        f"{toolkit_dir.name} declares weights.access='{_weights_access(toolkit_dir)}' but its AGENTS.md "
        f"'## Toolkit Notes' does not mention the gating"
    )


@pytest.mark.parametrize("toolkit_dir", _TOOLKITS, ids=_IDS)
def test_docs_ignore_markers_are_balanced(toolkit_dir: Path) -> None:
    """Every ``docs:ignore`` region in a published Markdown file opens and closes, in that order.

    The docs site strips these regions and treats an unmatched marker as a build failure, so a
    stray one takes the whole site build down rather than that one page. Moving a section between
    ``README.md`` and ``AGENTS.md`` is the way they come apart: the text travels and a marker is
    left behind, which neither file renders visibly because the markers are HTML comments.
    """
    for name in ("README.md", "AGENTS.md"):
        path = toolkit_dir / name
        if not path.exists():
            continue
        markers = re.findall(r"<!--\s*docs:ignore\s+(start|end)\s*-->", path.read_text())
        depth = 0
        for marker in markers:
            depth += 1 if marker == "start" else -1
            assert depth >= 0, f"{toolkit_dir.name}/{name} has a 'docs:ignore end' with no matching start"
            assert depth <= 1, f"{toolkit_dir.name}/{name} nests 'docs:ignore start' markers"
        assert depth == 0, f"{toolkit_dir.name}/{name} has a 'docs:ignore start' with no matching end"
