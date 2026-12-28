"""tests/style_consistency_tests/test_hardware_tables.py."""

from __future__ import annotations

import re

import pytest

from scripts.generate_hardware_tables import HEADING, render_hardware_section, section_body, toolkit_dirs

_TOOLKITS = sorted(toolkit_dirs().items())
_FIX = "Run scripts/generate_hardware_tables.py"


@pytest.mark.parametrize(("toolkit_dir", "has_env"), _TOOLKITS, ids=[path.name for path, _ in _TOOLKITS])
def test_readme_hardware_section_is_current(toolkit_dir, has_env):
    """Each toolkit README has a generated hardware section, current and directly after ``## Toolkit Notes``."""
    text = (toolkit_dir / "README.md").read_text()
    h2 = re.findall(r"^## .+$", text, re.MULTILINE)
    assert "## Toolkit Notes" in h2 and HEADING in h2, f"{toolkit_dir.name}/README.md has no '{HEADING}'. {_FIX}"
    assert h2[h2.index("## Toolkit Notes") + 1] == HEADING, (
        f"{toolkit_dir.name}/README.md must put '{HEADING}' directly after '## Toolkit Notes'"
    )
    assert section_body(text) == render_hardware_section(toolkit_dir, has_env), (
        f"{toolkit_dir.name}/README.md's hardware section is out of date. {_FIX}"
    )
