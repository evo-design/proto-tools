"""A selection flag's help text must say which of the three families it belongs to.

Flags that change which tests run fall into three families: ``--with-*`` also runs something the
suite skips by default, ``--only-*`` narrows the run to one kind of test, and ``--no-*`` /
``--*-only`` skip something that runs by default. The families look alike on the command line and
do opposite things, so a reader who guesses wrong either runs far more than intended or silently
verifies nothing.

Naming alone cannot carry the distinction, because established flags such as ``--benchmark`` and
``--multi-gpu`` restrict without an ``--only-`` prefix. So the first word of each gate flag's help
states its family, and this test keeps that true as flags are added.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

_CONFTEST = Path(__file__).resolve().parents[1] / "conftest.py"

# Every flag that changes which tests run, and the word its help must open with.
_EXPECTED_FAMILY = {
    "--cpu-only": "SKIP",
    "--gpu-only": "SKIP",
    "--no-envs": "SKIP",
    "--skip-ci": "SKIP",
    "--with-slow": "ALSO",
    "--with-extensive": "ALSO",
    "--with-ext": "ALSO",  # short alias of --with-extensive, same option
    "--with-network": "ALSO",
    "--only-slow": "ONLY",
    "--benchmark": "ONLY",
    "--multi-gpu": "ONLY",
    "--env-report": "ONLY",
}


def _declared_options() -> dict[str, str]:
    """Map every flag string declared via ``parser.addoption`` to that option's help text."""
    tree = ast.parse(_CONFTEST.read_text(encoding="utf-8"))
    options: dict[str, str] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "addoption"):
            continue
        help_text = ""
        for keyword in node.keywords:
            if keyword.arg == "help" and isinstance(keyword.value, ast.Constant):
                help_text = str(keyword.value.value)
        for arg in node.args:
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str) and arg.value.startswith("--"):
                options[arg.value] = help_text
    return options


@pytest.mark.parametrize(("flag", "family"), sorted(_EXPECTED_FAMILY.items()))
def test_gate_flag_help_opens_with_its_family(flag: str, family: str) -> None:
    """``--with-network`` must read "ALSO run ...", not "Run ...", which reads as ONLY."""
    options = _declared_options()
    assert flag in options, (
        f"{flag} is no longer declared in tests/conftest.py. If it was renamed, update "
        f"_EXPECTED_FAMILY here so the convention follows the new name."
    )
    assert options[flag].startswith(f"{family} "), (
        f"{flag} belongs to the {family} family, so its help must open with '{family} '. "
        f"It currently opens with: {options[flag][:60]!r}"
    )


def test_every_with_or_only_flag_declares_a_family() -> None:
    """A newly added --with-* or --only-* flag has to be listed above, not just named by convention."""
    prefixed = {f for f in _declared_options() if f.startswith(("--with-", "--only-"))}
    assert prefixed <= set(_EXPECTED_FAMILY), (
        f"These flags use a family prefix but are not listed in _EXPECTED_FAMILY, so nothing "
        f"checks their help text: {sorted(prefixed - set(_EXPECTED_FAMILY))}"
    )
