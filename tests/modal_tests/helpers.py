"""Shared discovery helpers for the Modal deployment tests.

These run offline: no Modal API calls, no GPU, no deploys.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO = Path(__file__).resolve().parent.parent.parent
MODAL_ROOT = REPO / "proto_tools" / "modal"


def service_modules() -> list[Path]:
    """Return every Modal service module."""
    return sorted(p for p in MODAL_ROOT.rglob("*_service.py") if "__pycache__" not in p.parts)


class FakeDict(dict):
    """A ``modal.Dict`` stand-in: a dict with its ``put``, optionally failing every operation."""

    def __init__(self, *, failing: bool = False) -> None:
        super().__init__()
        self.failing = failing

    def _check(self) -> None:
        if self.failing:
            raise ConnectionError("dict unavailable")

    def get(self, key: Any, default: Any = None) -> Any:
        self._check()
        return super().get(key, default)

    def put(self, key: Any, value: Any, *, skip_if_exists: bool = False) -> bool:
        self._check()
        if skip_if_exists and key in self:
            return False
        super().__setitem__(key, value)
        return True

    def __setitem__(self, key: Any, value: Any) -> None:
        self._check()
        super().__setitem__(key, value)


class FakeMSASearch:
    """Stands in for ``run_mmseqs2_homology_search``, answering each query with a two-row MSA."""

    def __init__(self, *, success: bool = True) -> None:
        self.calls = 0
        self.success = success

    def __call__(self, inputs: Any, _config: Any) -> Any:
        from proto_tools.entities.msa import MSA

        self.calls += 1
        results = []
        for query in inputs.queries:
            members = query if isinstance(query, list) else [query]
            msas = [MSA(aligned_sequences=[member.sequence] * 2) for member in members]
            results.append(SimpleNamespace(msas=msas, paired_msas=[None] * len(members)))
        errors = [] if self.success else ["the MSA server refused the search"]
        return SimpleNamespace(success=self.success, errors=errors, results=results)


#: Where the MSA preprocess methods import the search from, for ``monkeypatch.setattr``.
MSA_SEARCH = "proto_tools.tools.sequence_alignment.mmseqs2.homology_search.run_mmseqs2_homology_search"
