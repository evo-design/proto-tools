"""tests/style_consistency_tests/test_uses_gpu_device_kinds.py.

Guards the rule that a ``uses_gpu`` test runs on whichever GPU kind the machine has.

A ``uses_gpu`` test without a ``kind`` runs on a Mac with only mps visible, so it must ask for
``device="gpu"``, never a cuda device. A test about cuda itself pins the kind with
``uses_gpu(..., kind="cuda")``. Only device arguments are checked: ``device=``, ``devices=`` and
``gpus=`` keywords and dict entries with those keys. Messages and env values that name cuda are not.

``run_in_env`` resolves ``gpu`` among cuda only, so a test that reaches it on a GPU, directly or
through a helper in a ``tests/**/_*.py`` module, pins ``kind="cuda"`` too.

Also rejects a ``kind=`` that is not an accelerator kind, since the checks here read the mark
and a misspelled kind silently excludes the test from them.
"""

from __future__ import annotations

import ast
from functools import cache
from pathlib import Path

import pytest

_TESTS_ROOT = Path(__file__).parent.parent
_DEVICE_ARGUMENTS = frozenset({"device", "devices", "gpus"})


def _uses_gpu_kind(marks: list[ast.expr]) -> str | None:
    """Return ``"any"`` for a ``uses_gpu`` mark without ``kind`` (or ``kind=None``), its kind if pinned, or None if unmarked."""
    for mark in marks:
        for node in ast.walk(mark):
            call = node if isinstance(node, ast.Call) else None
            target = call.func if call else node
            if isinstance(target, ast.Attribute) and target.attr == "uses_gpu":
                kind = next((k.value for k in call.keywords if k.arg == "kind"), None) if call else None
                return kind.value if isinstance(kind, ast.Constant) and kind.value else "any"
    return None


def _module_marks(tree: ast.Module) -> list[ast.expr]:
    """Return the module's ``pytestmark`` value, or nothing."""
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "pytestmark" for t in node.targets):
            return [node.value]
    return []


def _names_cuda(node: ast.expr) -> bool:
    """Return whether ``node`` holds a string constant that is a cuda device, e.g. ``"cuda:0"``."""
    return any(
        isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.startswith("cuda") for n in ast.walk(node)
    )


def _cuda_device_arguments(test: ast.FunctionDef) -> list[int]:
    """Return the lines in ``test`` that pass a cuda device as a device argument."""
    lines = []
    for node in ast.walk(test):
        if isinstance(node, ast.Call):
            lines += [k.value.lineno for k in node.keywords if k.arg in _DEVICE_ARGUMENTS and _names_cuda(k.value)]
        elif isinstance(node, ast.Dict):
            lines += [
                value.lineno
                for key, value in zip(node.keys, node.values, strict=True)
                if isinstance(key, ast.Constant) and key.value in _DEVICE_ARGUMENTS and _names_cuda(value)
            ]
    return lines


def _gpu_run_in_env_calls(function: ast.FunctionDef, helpers: frozenset[str]) -> list[int]:
    """Return the lines in ``function`` that call ``run_in_env`` off cpu, or a helper that does."""
    lines = []
    for node in ast.walk(function):
        if not isinstance(node, ast.Call):
            continue
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
        device = next((k.value for k in node.keywords if k.arg == "device"), None)
        on_gpu = device is not None and not (isinstance(device, ast.Constant) and device.value == "cpu")
        if (name == "run_in_env" and on_gpu) or name in helpers:
            lines.append(node.lineno)
    return lines


def _gpu_run_in_env_helpers() -> frozenset[str]:
    """Return the test helper functions that call ``run_in_env`` off cpu, directly or through each other."""
    functions = [
        node
        for path in _TESTS_ROOT.rglob("_*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.FunctionDef)
    ]
    helpers: frozenset[str] = frozenset()
    while (found := frozenset(f.name for f in functions if _gpu_run_in_env_calls(f, helpers))) != helpers:
        helpers = found
    return helpers


@cache
def _any_kind_gpu_tests() -> list[tuple[Path, ast.FunctionDef]]:
    """Return each ``uses_gpu`` test that does not pin a kind, with its path under ``tests/``."""
    found = []
    for path in sorted(_TESTS_ROOT.rglob("test_*.py")):
        tree = ast.parse(path.read_text())
        module_kind = _uses_gpu_kind(_module_marks(tree))
        found += [
            (path.relative_to(_TESTS_ROOT), node)
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and node.name.startswith("test_")
            and (_uses_gpu_kind(node.decorator_list) or module_kind) == "any"
        ]
    return found


def _pinned_kinds() -> list[tuple[Path, int, str]]:
    """Return every constant ``kind=`` pinned on a ``uses_gpu`` mark, with its path and line."""
    found = []
    for path in sorted(_TESTS_ROOT.rglob("test_*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            target = node.func
            if not (isinstance(target, ast.Attribute) and target.attr == "uses_gpu"):
                continue
            kind = next((k.value for k in node.keywords if k.arg == "kind"), None)
            if isinstance(kind, ast.Constant) and isinstance(kind.value, str):
                found.append((path.relative_to(_TESTS_ROOT), kind.lineno, kind.value))
    return found


def test_pinned_uses_gpu_kinds_are_real_accelerator_kinds() -> None:
    """Every pinned ``kind=`` names an accelerator kind this repo knows about.

    A typo does not merely go unnoticed. ``_uses_gpu_kind`` returns the misspelling, which is
    neither ``"any"`` nor a real kind, so the test drops out of ``_any_kind_gpu_tests`` and
    escapes both guards below. The conftest raises on a bad kind too, but only over the items
    a run collects; this check covers the whole suite from any run, including CI's.
    """
    from proto_tools.utils.device import ACCELERATOR_KINDS, unknown_accelerator_kinds

    offenders = [
        f"{path}:{line}: {kind!r}" for path, line, kind in _pinned_kinds() if unknown_accelerator_kinds([kind])
    ]
    assert not offenders, (
        f"These uses_gpu(kind=...) marks name something that is not in ACCELERATOR_KINDS "
        f"{ACCELERATOR_KINDS}. A test marked this way is silently excluded from the kind checks "
        f"in this file:\n  " + "\n  ".join(offenders)
    )


@pytest.mark.parametrize(
    ("mark", "expected"),
    [("uses_gpu", "any"), ("uses_gpu(2)", "any"), ("uses_gpu(kind=None)", "any"), ("uses_gpu(kind='cuda')", "cuda")],
)
def test_uses_gpu_kind_reads_the_mark(mark: str, expected: str) -> None:
    """A ``kind=None`` mark runs on any GPU kind, so the cuda-device checks still cover it."""
    tree = ast.parse(f"@pytest.mark.{mark}\ndef f(): pass")
    assert _uses_gpu_kind(tree.body[0].decorator_list) == expected


def test_uses_gpu_tests_without_a_kind_do_not_run_in_env_on_a_gpu() -> None:
    """``run_in_env`` takes cuda only, so a test that runs on any GPU kind would fail on a Mac."""
    helpers = _gpu_run_in_env_helpers()
    offenders = [
        f"{path}:{line}" for path, node in _any_kind_gpu_tests() for line in _gpu_run_in_env_calls(node, helpers)
    ]
    assert not offenders, (
        "These uses_gpu tests run run_in_env on a GPU, which resolves among cuda only, but do not pin "
        "the kind. Mark them uses_gpu(..., kind='cuda') and pass device='cuda':\n  " + "\n  ".join(offenders)
    )


def test_uses_gpu_tests_without_a_kind_pass_no_cuda_device() -> None:
    """A test that runs on any GPU kind would refuse or skip on a Mac if it asked for cuda."""
    offenders = [f"{path}:{line}" for path, node in _any_kind_gpu_tests() for line in _cuda_device_arguments(node)]
    assert not offenders, (
        "These uses_gpu tests pass a cuda device but do not pin the kind. Pass device='gpu' so they "
        "run on any GPU, or mark them uses_gpu(..., kind='cuda') if they are about cuda:\n  " + "\n  ".join(offenders)
    )
