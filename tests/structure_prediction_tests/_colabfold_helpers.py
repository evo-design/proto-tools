"""tests/structure_prediction_tests/_colabfold_helpers.py.

Shared pieces for the tests of structure predictors on the ``colabfold`` backend.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.tools.structure_prediction import ComplexMSAs
from proto_tools.utils import run_in_env

_ROOT = Path(__file__).parents[2]
_CHECKS = Path(__file__).resolve().parent

# Two protein chains for the MSA parity scenarios.
PARITY_C, PARITY_D = "MKTAYIAKQRQISFVK", "GWSTELEKHREELK"


def homolog_rows(query: str, tag: str, count: int) -> list[str]:
    """Return ``count`` distinct homolog rows of ``query``, each traceable to its position by ``tag``.

    Args:
        query (str): The query sequence.
        tag (str): One residue letter, put at a different position in each row.
        count (int): How many rows.

    Returns:
        list[str]: The rows.
    """
    return [query[:index] + tag + query[index + 1 :] for index in range(count)]


def _aligned(query: str, tag: str, count: int) -> MSA:
    return MSA(aligned_sequences=[query, *homolog_rows(query, tag, count)])


def parity_scenarios() -> dict[str, tuple[list[str], ComplexMSAs | None]]:
    """Return the chains and MSAs of each MSA parity scenario; every homolog row is distinct, so each is traceable.

    Returns:
        dict[str, tuple[list[str], ComplexMSAs | None]]: The protein sequences and their MSAs, by scenario name.
    """
    c, d = PARITY_C, PARITY_D
    paired = {0: _aligned(c, "C", 5), 1: _aligned(d, "C", 5)}
    deep = {0: _aligned(c, "P", 7), 1: _aligned(d, "P", 3)}
    gapped = MSA(aligned_sequences=[d, "-" * len(d), *homolog_rows(d, "C", 3)])
    repeated = MSA(aligned_sequences=[c, *homolog_rows(c, "C", 3), *homolog_rows(c, "C", 2), c])
    return {
        "monomer": ([c], ComplexMSAs(per_chain={0: _aligned(c, "C", 6)})),
        "no_msa": ([c, d], None),
        "heteromer_unpaired": ([c, d], ComplexMSAs(per_chain={0: _aligned(c, "C", 6), 1: _aligned(d, "C", 3)})),
        "heteromer_paired": ([c, d], ComplexMSAs(per_chain=paired, paired=True)),
        "heteromer_paired_with_depth": ([c, d], ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True)),
        "homodimer_paired": ([c, c], ComplexMSAs(per_chain={0: paired[0], 1: paired[0]}, paired=True)),
        "homodimer_unpaired": ([c, c], ComplexMSAs(per_chain={0: paired[0], 1: paired[0]})),
        "one_chain_without_msa": ([c, d], ComplexMSAs(per_chain={0: _aligned(c, "C", 6)})),
        "short_chain": (
            [c, "MKTL"],
            ComplexMSAs(per_chain={0: _aligned(c, "C", 4), 1: _aligned("MKTL", "C", 3)}),
        ),
        "repeated_rows": ([c], ComplexMSAs(per_chain={0: repeated})),
        "all_gap_paired_row": ([c, d], ComplexMSAs(per_chain={0: _aligned(c, "C", 4), 1: gapped}, paired=True)),
    }


def featurised_msa_rows(
    toolkit: str, family: str, scenarios: dict[str, dict], tmp_path: Path, reference_check: str | None = None
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Run both backends' featurisers over the scenarios, each in its own env, and return the MSA rows they build.

    The reference's ``_<toolkit>_msa_features_env_check.py`` is run with the scenarios file and an
    output path, and prints ``<TOOLKIT>_MSA_FEATURES_OK``.

    Args:
        toolkit (str): The toolkit's directory name.
        family (str): The model's ``af3-featurise --family=`` name.
        scenarios (dict[str, dict]): Each scenario's input paths: ``job`` for ``cf-af3``, and the reference's own.
        tmp_path (Path): Where the listing and the two dumps are written.
        reference_check (str | None): The toolkit whose check the reference runs, when it shares another's.

    Returns:
        tuple[dict[str, dict], dict[str, dict]]: The reference's rows and the port's, by scenario name.

    Raises:
        AssertionError: If the port masks a cell for a model whose reference featuriser has no mask.
    """
    listing, reference, colabfold = (tmp_path / name for name in ("scenarios.json", "reference.json", "colabfold.json"))
    listing.write_text(json.dumps(scenarios))
    output = run_in_env(
        toolkit,
        script=str(_CHECKS / f"_{reference_check or toolkit}_msa_features_env_check.py"),
        args=[str(listing), str(reference)],
        timeout=1800,
    )
    assert f"{(reference_check or toolkit).upper()}_MSA_FEATURES_OK" in output, output
    output = run_in_env(
        toolkit,
        backend="colabfold",
        script=str(_CHECKS / "_colabfold_msa_features_env_check.py"),
        args=[family, str(listing), str(colabfold)],
    )
    assert "COLABFOLD_MSA_FEATURES_OK" in output, output
    expected, built = json.loads(reference.read_text()), json.loads(colabfold.read_text())
    for name, rows in built.items():
        # A reference without a mask reads every cell, so the port must mask none of them
        if "masks" not in expected[name]:
            assert all(all(mask) for mask in rows.pop("masks")), f"{name}: a masked MSA cell"
    return expected, built


def load_colabfold_worker(monkeypatch: pytest.MonkeyPatch, toolkit: str) -> tuple[ModuleType, list[dict]]:
    """Load a toolkit's ``standalone_colabfold/inference.py`` with its folds recorded instead of run.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        toolkit (str): The toolkit's directory name under ``structure_prediction``.

    Returns:
        tuple[ModuleType, list[dict]]: The worker module, and the keyword arguments of each ``fold`` call.
    """
    monkeypatch.syspath_prepend(str(_ROOT / "proto_tools/utils/standalone_helpers_source"))
    path = _ROOT / f"proto_tools/tools/structure_prediction/{toolkit}/standalone_colabfold/inference.py"
    spec = importlib.util.spec_from_file_location(f"_{toolkit}_colabfold_test_worker", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    folds: list[dict] = []
    monkeypatch.setattr(module, "fold", lambda job, **kwargs: folds.append(kwargs) or [])
    return module, folds


def allow_mocked_colabfold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Expose one fake CUDA GPU and bypass colabfold's hardware probe for mocked-dispatch tests."""
    import proto_tools.backends as backends
    from proto_tools.backends.colabfold import COLABFOLD
    from tests._gpu_mocks import install_fake_gpus

    install_fake_gpus(monkeypatch, 1)
    spec = backends.get_backend(COLABFOLD)
    monkeypatch.setitem(backends._BACKENDS, COLABFOLD, dataclasses.replace(spec, hardware_reason=lambda _device: None))
