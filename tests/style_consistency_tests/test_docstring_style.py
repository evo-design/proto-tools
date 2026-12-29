"""tests/style_consistency_tests/test_docstring_style.py.

Tests that multi-line docstrings follow Google style with type annotations
matching the actual function signatures and class annotations.

Each test checks every docstring and lists all violations: one pytest case per docstring costs far more
than the check itself.
"""

import re
from pathlib import Path

from docstring_parser import Docstring, DocstringStyle
from docstring_parser import parse as parse_docstring

from tests.style_consistency_tests.helpers import (
    collect_docstrings_with_annotations,
    extract_returns_type,
    find_continuation_indent_violations,
    normalize_type,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Only scan source code, not tests
_SOURCE_DIRS = ["proto_tools"]

_EXCLUDE_PATTERNS = [
    "proto_tools/tools/*/standalone/*",
    "proto_tools/tools/*/standalone_*/*",
    "tool_envs/*",
]


def _get_docstrings_with_annotations():
    return collect_docstrings_with_annotations(_REPO_ROOT, _SOURCE_DIRS, _EXCLUDE_PATTERNS)


_DOCSTRINGS = _get_docstrings_with_annotations()


def _parse(docstring: str) -> Docstring | None:
    """Parse a Google-style docstring, or return None if it cannot be parsed."""
    try:
        return parse_docstring(docstring, style=DocstringStyle.GOOGLE)
    except Exception:
        return None


# ── Tests ───────────────────────────────────────────────────────────────────


def test_docstring_types_match_signatures() -> None:
    """Every annotated parameter in Args: or Attributes: has the signature's type in parentheses after its name."""
    violations = []
    for file_path, name, docstring, annotations, *_ in _DOCSTRINGS:
        parsed = _parse(docstring)
        for param in parsed.params if parsed else []:
            sig_type = annotations.get(param.arg_name)
            if param.arg_name.startswith("*") or sig_type is None:
                continue
            norm_sig = normalize_type(sig_type)
            if param.type_name is None:
                violations.append(f"{file_path}::{name} {param.arg_name}: missing type (should be '{norm_sig}')")
            elif normalize_type(param.type_name) != norm_sig:
                violations.append(
                    f"{file_path}::{name} {param.arg_name}: docstring type '{param.type_name}' "
                    f"!= signature type '{sig_type}'"
                )
    assert not violations, "docstring param type mismatches:\n  " + "\n  ".join(violations)


def test_docstring_return_type_matches_signature() -> None:
    """A Returns: or Yields: section names the function's return annotation. Functions returning None are exempt."""
    violations = []
    for file_path, name, docstring, _, return_type, node_kind, _ in _DOCSTRINGS:
        if node_kind != "function" or return_type is None:
            continue
        norm_sig = normalize_type(return_type)
        parsed = _parse(docstring)
        if norm_sig == "None" or parsed is None or not parsed.returns:
            continue

        # Yields: documents the yielded element, while the signature says Iterator[...] / Generator[...]
        if parsed.returns.is_generator and (m := re.match(r"^(?:Iterator|Generator)\[(.+)\]$", norm_sig)):
            norm_sig = normalize_type(m.group(1))

        # docstring_parser can't handle union types with spaces ("str | None: description")
        doc_type = parsed.returns.type_name or extract_returns_type(docstring)
        if doc_type is None:
            violations.append(f"{file_path}::{name}: Returns: section missing type (should be '{norm_sig}')")
        elif normalize_type(doc_type) != norm_sig:
            violations.append(f"{file_path}::{name}: docstring '{doc_type}' != signature '{return_type}'")
    assert not violations, "docstring return type mismatches:\n  " + "\n  ".join(violations)


def test_docstring_continuation_indentation() -> None:
    """Continuation lines in docstring sections are indented further than the entry's first line."""
    violations = [
        f"{file_path}::{name} {section} line {lineno}: {text}"
        for file_path, name, docstring, *_ in _DOCSTRINGS
        for section, lineno, text in find_continuation_indent_violations(docstring)
    ]
    assert not violations, "continuation lines at entry indent (indent them further):\n  " + "\n  ".join(violations)
