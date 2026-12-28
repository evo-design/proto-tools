"""The input- and backend-refusal hooks must be spelled and shaped the way entry points call them.

A config that defines a differently named or differently shaped hook is never called. The tool still
runs, so nothing fails, and the refusal the hook expresses silently does not apply. The sibling
guard on ``remote_unsupported_reason`` exists because three configs were once in that state after a
rename; these hooks are refused the same way before anyone writes a fourth.
"""

import ast
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent.parent / "proto_tools"

# Each hook entry points and resolution call, and the arguments it is called with.
HOOKS = {
    "invalid_input_reason": ["self", "inputs"],
    "incompatible_backend_reason": ["self", "backend", "device"],
    "incompatible_input_reason": ["self", "inputs", "backend", "device"],
}


def _refusal_methods() -> list[tuple[Path, str, list[str]]]:
    """Return every class method whose name reads like one of these hooks, with its argument names."""
    found = []
    for path in sorted(_PACKAGE_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text())
        for cls_node in ast.walk(tree):
            if not isinstance(cls_node, ast.ClassDef):
                continue
            found.extend(
                (path, node.name, [a.arg for a in node.args.args])
                for node in cls_node.body
                if isinstance(node, ast.FunctionDef)
                and node.name.startswith(("incompatible_", "invalid_"))
                and node.name.endswith("_reason")
            )
    return found


def test_only_the_hook_names_resolution_calls_exist():
    """A stale name is dead code, and dead code here means an unenforced refusal."""
    wrong = [f"{p.relative_to(_PACKAGE_ROOT)}::{name}" for p, name, _ in _refusal_methods() if name not in HOOKS]
    called = ", ".join(sorted(HOOKS))
    assert not wrong, f"these will never be called; entry points call {called}:\n  " + "\n  ".join(wrong)


@pytest.mark.parametrize(
    ("path", "name", "args"),
    [method for method in _refusal_methods() if method[1] in HOOKS],
    ids=lambda v: getattr(v, "name", str(v)),
)
def test_every_hook_takes_what_it_is_called_with(path: Path, name: str, args: list[str]):
    """A hook missing an argument cannot be called at all, and one with extras is called without them."""
    assert args == HOOKS[name], f"{path.name}::{name} takes {args}, not {HOOKS[name]}"
