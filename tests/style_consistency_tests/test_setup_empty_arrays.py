"""setup.sh scripts expand arrays that may be empty so that bash before 4.4 accepts them under ``set -u``."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "proto_tools"
_SCRIPTS = sorted([*_PACKAGE_ROOT.glob("tools/*/*/standalone/setup.sh"), *_PACKAGE_ROOT.glob("shared_envs/*/setup.sh")])
_EMPTY_ARRAY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=\(\)", re.MULTILINE)


@pytest.mark.parametrize("script", _SCRIPTS, ids=[str(s.relative_to(_PACKAGE_ROOT)) for s in _SCRIPTS])
def test_possibly_empty_arrays_are_guarded(script: Path) -> None:
    text = script.read_text()
    bare = [name for name in _EMPTY_ARRAY.findall(text) if re.search(rf'(?<!\+)"\$\{{{name}\[@\]\}}"', text)]
    assert not bare, (
        f'{script}: bash < 4.4 rejects an empty array under set -u; expand {bare} as ${{NAME[@]+"${{NAME[@]}}"}}'
    )
