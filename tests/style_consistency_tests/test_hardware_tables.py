"""tests/style_consistency_tests/test_hardware_tables.py."""

from __future__ import annotations

import re

import pytest

from scripts.generate_hardware_tables import HEADING, render_hardware_section, section_body, toolkit_specs

_TOOLKITS = sorted(toolkit_specs().items())
_FIX = "Run scripts/generate_hardware_tables.py"


@pytest.mark.parametrize(("toolkit_dir", "specs"), _TOOLKITS, ids=[path.name for path, _ in _TOOLKITS])
def test_readme_hardware_section_is_current(toolkit_dir, specs):
    """Each toolkit README has a generated hardware section, current and directly after ``## Tools``."""
    text = (toolkit_dir / "README.md").read_text()
    h2 = re.findall(r"^## .+$", text, re.MULTILINE)
    assert "## Tools" in h2 and HEADING in h2, f"{toolkit_dir.name}/README.md has no '{HEADING}'. {_FIX}"
    assert h2[h2.index("## Tools") + 1] == HEADING, (
        f"{toolkit_dir.name}/README.md must put '{HEADING}' directly after '## Tools'"
    )
    assert section_body(text) == render_hardware_section(specs), (
        f"{toolkit_dir.name}/README.md's hardware section is out of date. {_FIX}"
    )


def test_tools_that_differ_get_a_column_each_naming_their_verified_backends():
    """Boltz-2's reference has no macOS build; colabfold has, and only ``boltz2-prediction`` runs on it."""
    specs = next(specs for path, specs in _TOOLKITS if path.name == "boltz2")
    section = render_hardware_section(specs).splitlines()
    assert "<th><code>boltz2-prediction</code></th><th><code>boltz2-affinity</code></th>" in section[1]
    row = next(line for line in section if "macOS" in line)
    assert '<td align="center" nowrap>✓ colabfold</td><td align="center" nowrap>–</td>' in row  # noqa: RUF001
