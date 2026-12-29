"""setup.sh scripts expand arrays that may be empty so that bash before 4.4 accepts them under ``set -u``."""

from __future__ import annotations

import re
from pathlib import Path

from tests.style_consistency_tests.helpers import toolkit_backend_folders

_PACKAGE_ROOT = Path(__file__).resolve().parents[2] / "proto_tools"
_SCRIPTS = sorted(
    [
        *(d / "setup.sh" for d in toolkit_backend_folders(_PACKAGE_ROOT / "tools") if (d / "setup.sh").is_file()),
        *_PACKAGE_ROOT.glob("shared_envs/*/setup.sh"),
    ]
)
_EMPTY_ARRAY = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)=\(\)", re.MULTILINE)


def test_possibly_empty_arrays_are_guarded() -> None:
    bare = []
    for script in _SCRIPTS:
        text = script.read_text()
        bare += [
            f"{script.relative_to(_PACKAGE_ROOT)}: {name}"
            for name in _EMPTY_ARRAY.findall(text)
            if re.search(rf'(?<!\+)"\$\{{{name}\[@\]\}}"', text)
        ]
    assert not bare, (
        'bash < 4.4 rejects an empty array under set -u; expand each as ${NAME[@]+"${NAME[@]}"}:\n  '
        + "\n  ".join(bare)
    )
