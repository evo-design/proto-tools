#!/usr/bin/env python
"""Regenerate the hardware compatibility section of every toolkit README. Run after editing a ``platforms.yaml``.

Each toolkit README has a generated ``## Hardware Compatibility`` section directly after ``## Toolkit Notes``. It says
whether the toolkit's environment is verified on, untested on or incompatible with each platform, with any build note
or reason, from the ``platforms.yaml`` in its ``standalone/`` (see ``notes/tool-environments.md``). A toolkit without its own environment runs in the main process, so it runs
wherever proto-tools does.
"""

from __future__ import annotations

import html
import re
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

HEADING = "## Hardware Compatibility"

# Display order and names of the platforms.
PLATFORM_NAMES = {"linux-x86_64": "Linux x86_64", "linux-aarch64": "Linux aarch64", "darwin-arm64": "macOS arm64"}
VERIFIED, UNTESTED, INCOMPATIBLE = "✓", "–", "✗"  # noqa: RUF001 -- an en dash reads as an empty cell, unlike a hyphen
LEGEND = {UNTESTED: "not yet tested on this platform", INCOMPATIBLE: "incompatible with this platform"}

__all__ = ["HEADING", "render_hardware_section", "section_body", "toolkit_dirs", "update_readmes"]


def toolkit_dirs() -> dict[Path, bool]:
    """Return whether each toolkit has its own environment, from the registry.

    Returns:
        dict[Path, bool]: The own-environment flag per toolkit directory.
    """
    from proto_tools.tools.tool_registry import ToolRegistry

    has_env: dict[Path, bool] = defaultdict(bool)
    for spec in ToolRegistry._registry.values():
        if spec.category != "testing":
            has_env[spec.toolkit_dir] |= spec.has_standalone_env
    return dict(has_env)


def render_hardware_section(toolkit_dir: Path, has_env: bool) -> str:
    """Render the body of one toolkit's hardware compatibility section, without its heading.

    Args:
        toolkit_dir (Path): The toolkit directory.
        has_env (bool): Whether it has its own environment.

    Returns:
        str: The section's body as Markdown.
    """
    from proto_tools.utils.platforms import Platforms, read_platforms

    # The repository's own file, never a PROTO_<TOOLKIT>_STANDALONE_DIR override
    platforms = read_platforms(toolkit_dir / "standalone") if has_env else Platforms(dict.fromkeys(PLATFORM_NAMES))

    # HTML, since a Markdown table can't size its Notes column to fill the page
    lines = [
        "<table>",
        '<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>',
    ]
    for key, name in PLATFORM_NAMES.items():
        if key in platforms.verified:
            mark, note = VERIFIED, platforms.verified[key] or ""
        elif key in platforms.incompatible:
            mark, note = INCOMPATIBLE, platforms.incompatible[key]
        else:
            mark, note = UNTESTED, ""
        platform = name.replace(" ", "&nbsp;")
        lines.append(f'<tr><td>{platform}</td><td align="center">{mark}</td><td>{html.escape(note)}</td></tr>')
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
    """Return the README with its hardware section set to ``body``, added after ``## Toolkit Notes`` if absent."""
    section = f"{HEADING}\n\n{body}\n"
    current = re.search(rf"^{HEADING}\s*\n.*?(?=^## |\Z)", text, re.MULTILINE | re.DOTALL)
    if current is not None:
        rest = text[current.end() :]
        gap = "\n" if rest else ""
        return f"{text[: current.start()]}{section}{gap}{rest}"
    notes = re.search(r"^## Toolkit Notes\s*$", text, re.MULTILINE)
    if notes is None:
        raise ValueError("README has no '## Toolkit Notes' section to place the hardware section after")
    following = re.search(r"^## ", text[notes.end() :], re.MULTILINE)
    if following is None:
        return f"{text.rstrip()}\n\n{section}"
    cut = notes.end() + following.start()
    return f"{text[:cut].rstrip()}\n\n{section}\n{text[cut:]}"


def update_readmes() -> list[Path]:
    """Write every toolkit README's hardware section.

    Returns:
        list[Path]: The READMEs that changed.
    """
    changed = []
    for toolkit_dir, has_env in sorted(toolkit_dirs().items()):
        readme = toolkit_dir / "README.md"
        text = readme.read_text()
        updated = _with_section(text, render_hardware_section(toolkit_dir, has_env))
        if updated != text:
            readme.write_text(updated)
            changed.append(readme)
    return changed


if __name__ == "__main__":
    changed = update_readmes()
    print(f"{len(changed)} README(s) updated" if changed else "Every toolkit README is up to date")
