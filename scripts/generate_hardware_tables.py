#!/usr/bin/env python
"""Regenerate the hardware compatibility section of every toolkit README. Run after editing a ``platforms.yaml``.

Each toolkit README has a generated ``## Hardware Compatibility`` section directly after ``## Tools``. It says
whether each tool is verified on, untested on or incompatible with each platform, with any build note or reason, from
the ``platforms.yaml`` of every backend the tool runs on (see ``notes/tool-environments.md``). A tool is compatible
with a platform when one of its backends is verified there. A toolkit whose tools all run on one backend and agree
gets one Compatible column. Otherwise each tool gets a column, which names the verified backends when the toolkit has
more than one. A tool without its own environment runs in the main process, so it runs wherever proto-tools does.
"""

from __future__ import annotations

import html
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

if TYPE_CHECKING:
    from proto_tools.tools.tool_registry import ToolSpec

# One platform of one tool: its mark, the backends verified on it, and their build notes or incompatibility reasons.
_Cell = tuple[str, tuple[str, ...], tuple[str, ...]]

HEADING = "## Hardware Compatibility"

# Display order and names of the platforms.
PLATFORM_NAMES = {"linux-x86_64": "Linux x86_64", "linux-aarch64": "Linux aarch64", "darwin-arm64": "macOS arm64"}
VERIFIED, UNTESTED, INCOMPATIBLE = "✓", "–", "✗"  # noqa: RUF001 -- an en dash reads as an empty cell, unlike a hyphen
LEGEND = {UNTESTED: "not yet tested on this platform", INCOMPATIBLE: "incompatible with this platform"}

__all__ = ["HEADING", "render_hardware_section", "section_body", "toolkit_specs", "update_readmes"]


def toolkit_specs() -> dict[Path, list[ToolSpec]]:
    """Return the registered tools of each toolkit directory.

    Returns:
        dict[Path, list[ToolSpec]]: The tool specs per toolkit directory, in registration order.
    """
    from proto_tools.tools.tool_registry import ToolRegistry

    specs: dict[Path, list[ToolSpec]] = defaultdict(list)
    for spec in ToolRegistry._registry.values():
        if spec.category != "testing":
            specs[spec.toolkit_dir].append(spec)
    return dict(specs)


def _backends(spec: ToolSpec) -> list[str]:
    """Return the backends a tool runs on, the reference first."""
    from proto_tools.backends import REFERENCE

    return sorted(spec.config_model.supported_backend_devices, key=lambda backend: backend != REFERENCE)


def _cells(spec: ToolSpec) -> dict[str, _Cell]:
    """Return one tool's cell per platform."""
    from proto_tools.backends import standalone_dir_name
    from proto_tools.utils.platforms import read_platforms

    if not spec.has_standalone_env:
        return dict.fromkeys(PLATFORM_NAMES, (VERIFIED, (), ()))

    # The repository's own files, never a PROTO_<TOOLKIT>_STANDALONE_DIR override; a backend without a folder runs from standalone/
    folders = {backend: spec.toolkit_dir / standalone_dir_name(backend) for backend in _backends(spec)}
    platforms = {
        backend: read_platforms(folder if folder.is_dir() else spec.toolkit_dir / "standalone")
        for backend, folder in folders.items()
    }

    cells: dict[str, _Cell] = {}
    for key in PLATFORM_NAMES:
        verified = {backend: p.verified[key] for backend, p in platforms.items() if key in p.verified}
        reasons = [p.incompatible[key] for p in platforms.values() if key in p.incompatible]
        if verified:
            cells[key] = (VERIFIED, tuple(verified), tuple(dict.fromkeys(filter(None, verified.values()))))
        elif reasons:
            cells[key] = (INCOMPATIBLE, (), tuple(dict.fromkeys(reasons)))
        else:
            cells[key] = (UNTESTED, (), ())
    return cells


def render_hardware_section(specs: list[ToolSpec]) -> str:
    """Render the body of one toolkit's hardware compatibility section, without its heading.

    Args:
        specs (list[ToolSpec]): The toolkit's tools.

    Returns:
        str: The section's body as Markdown.
    """
    cells = {spec.key: _cells(spec) for spec in specs}
    several_backends = any(len(_backends(spec)) > 1 for spec in specs)
    per_tool = several_backends or len({tuple(tool.items()) for tool in cells.values()}) > 1
    notes = {
        key: " ".join(dict.fromkeys(note for tool in cells.values() for note in tool[key][2])) for key in PLATFORM_NAMES
    }

    nowrap = " nowrap" if several_backends else ""  # a cell that names backends stays on one line

    # HTML, since a Markdown table can't size its Notes column to fill the page
    columns = "".join(f"<th><code>{key}</code></th>" for key in cells) if per_tool else "<th>Compatible</th>"
    lines = ["<table>", f'<tr><th align="left">Platform</th>{columns}<th align="left" width="100%">Notes</th></tr>']
    for key, name in PLATFORM_NAMES.items():
        shown = cells.values() if per_tool else [next(iter(cells.values()))]
        marks = "".join(
            f'<td align="center"{nowrap}>{" ".join(filter(None, [mark, ", ".join(backends) if nowrap else ""]))}</td>'
            for mark, backends, _ in (tool[key] for tool in shown)
        )
        lines.append(f"<tr><td>{name.replace(' ', '&nbsp;')}</td>{marks}<td>{html.escape(notes[key])}</td></tr>")
    lines += ["</table>", "", ". ".join(f"{mark} {meaning}" for mark, meaning in LEGEND.items()) + "."]
    return "\n".join(lines)


def section_body(text: str) -> str | None:
    """Return the body of a README's hardware section, from its heading to the next H2, or None without one.

    Args:
        text (str): The README's contents.

    Returns:
        str | None: The section's body, stripped of surrounding blank lines.
    """
    match = re.search(rf"^{HEADING}\s*\n(.*?)(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    return None if match is None else match.group(1).strip()


def _with_section(text: str, body: str) -> str:
    """Return the README with its hardware section set to ``body``, added after ``## Tools`` if absent."""
    section = f"{HEADING}\n\n{body}\n"
    current = re.search(rf"^{HEADING}\s*\n.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if current is not None:
        rest = text[current.end() :]
        gap = "\n" if rest else ""
        return f"{text[: current.start()]}{section}{gap}{rest}"
    tools = re.search(r"^## Tools\s*$", text, re.MULTILINE)
    if tools is None:
        raise ValueError("README has no '## Tools' section to place the hardware section after")
    following = re.search(r"^## ", text[tools.end() :], re.MULTILINE)
    if following is None:
        return f"{text.rstrip()}\n\n{section}"
    cut = tools.end() + following.start()
    return f"{text[:cut].rstrip()}\n\n{section}\n{text[cut:]}"


def update_readmes() -> list[Path]:
    """Write every toolkit README's hardware section.

    Returns:
        list[Path]: The READMEs that changed.
    """
    changed = []
    for toolkit_dir, specs in sorted(toolkit_specs().items()):
        readme = toolkit_dir / "README.md"
        text = readme.read_text()
        updated = _with_section(text, render_hardware_section(specs))
        if updated != text:
            readme.write_text(updated)
            changed.append(readme)
    return changed


if __name__ == "__main__":
    changed = update_readmes()
    print(f"{len(changed)} README(s) updated" if changed else "Every toolkit README is up to date")
