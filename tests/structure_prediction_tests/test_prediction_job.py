"""tests/structure_prediction_tests/test_prediction_job.py.

Tests for the ``cf-af3`` job and metrics in ``prediction_job.py``: job JSON with inline MSAs and SMILES ligands, and
metrics read from a fold's confidences.
"""

from __future__ import annotations

import pytest

from proto_tools.tools.structure_prediction.prediction_job import (
    InlineMSA,
    colabfold_fold_metrics,
    colabfold_job,
    colabfold_metrics,
)
from proto_tools.tools.structure_prediction.shared_data_models import Complex

_A, _B = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ"
_SMILES = "CC(=O)Nc1ccc(O)cc1C#N"


def test_job_inlines_each_chains_rows_and_keeps_smiles_ligands():
    """Paired rows carry plain row-number headers, so cf-af3 pairs them by position; a chain without rows stays empty."""
    hit = _A.replace("K", "R", 1)
    job = colabfold_job(Complex(chains=[_A, _B, _SMILES]), "job", [7], {0: InlineMSA(unpaired=[_A], paired=[_A, hit])})

    first, second, ligand = (next(iter(entry.values())) for entry in job["sequences"])
    assert first["unpairedMsa"] == f">query\n{_A}\n"
    assert first["pairedMsa"] == f">query\n{_A}\n>1\n{hit}\n"
    assert (second["unpairedMsa"], second["pairedMsa"]) == ("", "")
    assert ligand == {"id": "C", "smiles": _SMILES}
    assert job["modelSeeds"] == [7]


_SUMMARY = {
    "ptm": 0.9,
    "iptm": 0.8,
    "ranking_score": 0.85,
    "mean_plddt": 80.0,
    "fraction_disordered": 0.1,
    "has_clash": 0.0,
    "chain_ptm": [0.9, 0.7],
    "chain_plddt": [85.0, 70.0],
    "chain_pair_iptm": [[0.9, 0.8], [0.8, 0.7]],
}


def test_metrics_derive_pde_aggregates():
    """Tokens 0-1 are chain A, token 2 chain B; uniform contact probabilities make each a plain mean."""
    pde = [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]]
    confidences = {
        "pae": [[1.0, 2.0, 3.0]] * 3,
        "pde": pde,
        "contact_probs": [[1.0] * 3] * 3,
        "token_chain_ids": ["A", "A", "B"],
    }
    metrics = colabfold_metrics(confidences, _SUMMARY)
    assert metrics["gpde"] == pytest.approx(12 / 9)
    assert metrics["complex_pde"] == pytest.approx(12 / 6)
    assert metrics["complex_ipde"] == pytest.approx(10 / 4, rel=1e-5)
    assert metrics["avg_pae"] == pytest.approx(2.0)
    assert (metrics["iptm"], metrics["has_clash"]) == (0.8, False)


def test_metrics_rescale_every_plddt_cf_af3_writes_on_0_to_100():
    """``cf-af3`` writes ``mean_plddt`` and ``chain_plddt`` on AlphaFold 3's 0-100 scale.

    Every toolkit here reports pLDDT on 0 to 1, so the helper divides once rather than leaving
    each caller to remember. A caller that forgot produced a metric a hundred times its declared
    maximum, which no type check catches because both scales are floats.
    """
    metrics = colabfold_metrics({"pae": [[1.0]]}, _SUMMARY)
    assert metrics["plddt"] == pytest.approx(0.8)
    assert metrics["chain_plddt"] == pytest.approx([0.85, 0.70])
    # pTM and ipTM are already 0 to 1 upstream and must pass through untouched.
    assert (metrics["chain_ptm"], metrics["chain_pair_iptm"]) == ([0.9, 0.7], [[0.9, 0.8], [0.8, 0.7]])


def test_metrics_of_a_single_chain_without_pde():
    summary = {key: value for key, value in _SUMMARY.items() if key != "iptm"}
    metrics = colabfold_metrics({"pae": [[0.5]]}, summary)
    assert metrics["iptm"] is None
    assert "gpde" not in metrics


def test_pde_means_over_no_contacts_are_none():
    """A one-residue fold (cf-af3 reports zero contact probability) has no pair to average."""
    summary = {key: value for key, value in _SUMMARY.items() if key != "iptm"}
    confidences = {"pae": [[0.5]], "pde": [[21.4]], "contact_probs": [[0.0]], "token_chain_ids": ["A"]}
    metrics = colabfold_metrics(confidences, summary)
    assert (metrics["gpde"], metrics["complex_pde"], metrics["complex_ipde"]) == (None, None, 0.0)


def test_fold_metrics_read_a_summary_the_ef2_ports_actually_write():
    """``cf-ef2`` writes no per-chain pLDDT on Apple silicon, and writes it conditionally on CUDA.

    The Metal build's ``ef2/output.mm`` emits ``chain_ptm``, ``chain_iptm`` for a multimer,
    ``chain_pair_iptm``, ``ptm``, ``iptm`` and ``mean_plddt``, and nothing else. The CUDA build
    writes ``chain_plddt`` only when its atom and pLDDT arrays agree in length. So a reader that
    subscripts it fails every fold on a Mac, which is the default path there.
    """
    summary = {"chain_ptm": [0.9], "chain_pair_iptm": [[0.9]], "ptm": 0.7, "iptm": None, "mean_plddt": 80.0}
    metrics = colabfold_fold_metrics({"pae": [[1.0, 3.0]]}, summary)
    assert (metrics["ptm"], metrics["iptm"], metrics["plddt"]) == (0.7, None, 0.8)
    assert metrics["avg_pae"] == pytest.approx(2.0)
