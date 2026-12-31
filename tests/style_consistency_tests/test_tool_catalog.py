"""tests/style_consistency_tests/test_tool_catalog.py."""

from __future__ import annotations

from scripts.generate_tool_catalog import END, README_PATH, START, render_tool_catalog


def test_readme_tool_catalog_is_current():
    """The README's tool catalog must list every registered toolkit."""
    section = README_PATH.read_text().split(START, 1)[1].split(END, 1)[0]
    assert section == f"\n{render_tool_catalog()}\n", (
        "README.md's tool catalog is out of date. Run scripts/generate_tool_catalog.py"
    )
