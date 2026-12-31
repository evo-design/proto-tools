"""Tests that setup.sh checks flash-attn's CUDA extension the way it loads at runtime."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "proto_tools"
_SCRIPTS = sorted(path for path in _PACKAGE_ROOT.rglob("setup.sh") if "flash_attn_2_cuda" in path.read_text())
_PYTHON_CHECK = re.compile(r"""python3?\s+-c\s+(["'])(.*?)\1""")


@pytest.mark.parametrize("script", _SCRIPTS, ids=[str(p.relative_to(_PACKAGE_ROOT)) for p in _SCRIPTS])
def test_flash_attn_extension_check_imports_torch_first(script: Path) -> None:
    # flash_attn_2_cuda links libc10.so, which only resolves once torch is imported, so a bare import always fails.
    bare = [
        code
        for _quote, code in _PYTHON_CHECK.findall(script.read_text())
        if "flash_attn_2_cuda" in code and not re.match(r"import torch\b", code)
    ]
    assert not bare, f"{script}: import torch before flash_attn_2_cuda in {bare}"
