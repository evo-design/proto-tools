"""tests/style_consistency_tests/test_field_docs.py.

Tests that every tool input/config/output field resolves to per-field
documentation extracted from class docstrings. This text is the source for the
schema's ``x-proto-doc`` annotation, so the coverage check guards that surface.
"""

import pytest

from proto_tools.tools.tool_registry import ToolRegistry
from proto_tools.utils.tool_docs import field_docs_from_docstrings
from proto_tools.utils.tool_io import OUTPUT_METADATA_FIELDS


def _missing_docs(model, exclude=frozenset()):
    """Return fields of ``model`` that resolve to no docstring documentation."""
    docs = field_docs_from_docstrings(model)
    return [name for name in model.model_fields if name not in exclude and not docs.get(name)]


@pytest.mark.parametrize("spec", ToolRegistry.list_all(), ids=lambda spec: spec.key)
def test_every_field_has_docstring_doc(spec):
    """Every input, config and output field must resolve to non-empty docstring documentation.

    ``field_docs_from_docstrings`` walks the MRO and parses each class's own
    Google-style ``Attributes:`` section. Every field, including those inherited
    from a base config, must produce extractable help text so the schema's
    per-field ``x-proto-doc`` annotation is always populated. Framework-managed
    output metadata (``tool_id``, ``execution_time``, etc.) is excluded, since it
    is not part of a tool's authored output docstring.
    """
    missing = {
        spec.input_model.__name__: _missing_docs(spec.input_model),
        spec.config_model.__name__: _missing_docs(spec.config_model),
        spec.output_model.__name__: _missing_docs(spec.output_model, exclude=OUTPUT_METADATA_FIELDS),
    }
    missing = {model: fields for model, fields in missing.items() if fields}
    assert not missing, (
        f"{spec.key} has no docstring documentation for fields: {missing}. "
        "Document each field in its class's Google-style 'Attributes:' section."
    )
