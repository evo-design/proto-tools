#!/usr/bin/env python
"""Regenerate the README's tool catalog. Run after adding a toolkit.

The catalog groups the tool categories into a few sections, each a centered row of its toolkits' card
images linked to the toolkit's folder. A card shows the toolkit's name, so the catalog adds no caption.
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

README_PATH = REPO / "README.md"
START = "<!-- tool-catalog:start -->"
END = "<!-- tool-catalog:end -->"

IMAGE_URL = "https://proto-bio.github.io/proto-assets/images/tool/{toolkit}/carousel.png"
IMAGE_WIDTH = 200

# Catalog sections in display order, each with the tool categories it shows.
SECTIONS = {
    "Language models": ("causal_models", "masked_models"),
    "Structure prediction and design": ("structure_prediction", "structure_design", "structure_dynamics"),
    "Structure analysis": ("structure_alignment", "structure_scoring", "molecular_docking"),
    "Sequence design": ("binder_design", "inverse_folding", "mutagenesis"),
    "Sequence scoring": ("sequence_scoring", "rna_splicing", "epitope_prediction"),
    "Annotation and alignment": ("gene_annotation", "orf_prediction", "sequence_alignment"),
    "Databases": ("database_retrieval",),
}

__all__ = ["END", "README_PATH", "START", "render_tool_catalog", "update_readme"]


def _card(toolkit_dir: Path) -> str:
    """Return the toolkit's card image, which shows its name, linked to its folder."""
    name = toolkit_dir.name
    link = f"{toolkit_dir.relative_to(REPO).as_posix()}/"
    return f'<a href="{link}"><img src="{IMAGE_URL.format(toolkit=name)}" width="{IMAGE_WIDTH}" alt="{name}"></a>'


def render_tool_catalog() -> str:
    """Render the catalog as Markdown.

    Returns:
        str: The section's body, between the README markers.

    Raises:
        ValueError: If a tool category is in no section of ``SECTIONS``.
    """
    from proto_tools.tools.tool_registry import ToolRegistry

    categories: dict[str, set[Path]] = defaultdict(set)
    for spec in ToolRegistry._registry.values():
        if spec.category != "testing":
            categories[spec.category].add(spec.toolkit_dir)

    unplaced = categories.keys() - {category for members in SECTIONS.values() for category in members}
    if unplaced:
        raise ValueError(f"Add these tool categories to a section in SECTIONS: {sorted(unplaced)}")

    lines = [""]
    for title, members in SECTIONS.items():
        toolkits = sorted(set().union(*(categories[category] for category in members)), key=lambda path: path.name)
        lines += [
            f'<h3 align="center">{title}</h3>',
            '<p align="center">',
            *(_card(toolkit_dir) for toolkit_dir in toolkits),
            "</p>",
            "",
        ]
    return "\n".join(lines)


def update_readme() -> bool:
    """Write the rendered catalog between the README's markers.

    Returns:
        bool: Whether the README changed.
    """
    text = README_PATH.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    updated = f"{head}{START}\n{render_tool_catalog()}\n{END}{tail}"
    if updated == text:
        return False
    README_PATH.write_text(updated)
    return True


if __name__ == "__main__":
    print("README.md updated" if update_readme() else "README.md already up to date")
