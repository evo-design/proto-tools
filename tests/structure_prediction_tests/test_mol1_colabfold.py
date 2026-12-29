"""tests/structure_prediction_tests/test_mol1_colabfold.py.

Tests for Mol-1 on the ``colabfold`` backend: the job the host builds, the ``cf-af3`` flags the
worker turns its settings into, and Mol-1's metrics read back from the fold's confidences. A real
fold is the ``uses_gpu`` test at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools import Chain, Mol1Config, Mol1Input, run_mol1_prediction
from proto_tools.tools.structure_prediction import Complex, ComplexMSAs
from proto_tools.tools.structure_prediction.mol1.helpers import complex_to_mol1_json
from proto_tools.tools.structure_prediction.mol1.mol1_prediction import _write_msas, colabfold_mol1_job
from tests._structure_fixtures import synthetic_cif
from tests.structure_prediction_tests._colabfold_helpers import (
    allow_mocked_colabfold,
    featurised_msa_rows,
    homolog_rows,
    load_colabfold_worker,
    parity_scenarios,
)
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_A, _B = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ"

_CONFIDENCES = {
    "pae": [[1.0, 2.0], [3.0, 4.0]],
    "pde": [[0.0, 2.0], [2.0, 0.0]],
    "contact_probs": [[0.0, 1.0], [1.0, 0.0]],
    "token_chain_ids": ["A", "B"],
}
_SUMMARY = {
    "ptm": 0.7,
    "iptm": 0.6,
    "ranking_score": 0.65,
    "mean_plddt": 80.0,
    "fraction_disordered": 0.1,
    "has_clash": 0.0,
    "chain_ptm": [0.9, 0.7],
    "chain_plddt": [85.0, 70.0],
    "chain_pair_iptm": [[0.9, 0.6], [0.6, 0.7]],
}


@pytest.fixture
def sent(monkeypatch):
    """Answer every dispatch with two samples, the second ranked higher, and record what was sent."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        # cf-af3 rounds the score in both summaries to the same 0.65; its ranking CSV, which
        # colabfold.fold reads into "ranking_score", is all that tells the two samples apart.
        better = {**_SUMMARY, "ptm": 0.8}
        return {
            "samples": [
                {
                    "structure": synthetic_cif(["A", "B"]),
                    "confidences": _CONFIDENCES,
                    "summary": summary,
                    "ranking_score": score,
                }
                for summary, score in ((_SUMMARY, 0.65), (better, 0.9))
            ]
        }

    allow_mocked_colabfold(monkeypatch)
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.mol1.mol1_prediction.ToolInstance.dispatch", fake_dispatch
    )
    return calls


def _run(msas: ComplexMSAs | None = None, count: int = 1, **settings):
    complexes = [Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in (_A, _B)])] * count
    config = Mol1Config(backend="colabfold", use_msa=False, **settings)
    result = run_mol1_prediction(Mol1Input(complexes=complexes, msas=[msas] * count if msas else None), config)
    assert result.success, result.errors
    return result.structures


def test_paired_rows_go_in_the_paired_slot_and_a_chain_without_rows_keeps_none(sent):
    paired = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)])}
    deep = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 4)])}
    (structure,) = _run(ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True))
    first, second = (next(iter(entry.values())) for entry in sent[0]["job"]["sequences"])
    assert first["unpairedMsa"].splitlines()[1::2] == [_A, *homolog_rows(_A, "P", 4)]
    assert first["pairedMsa"].splitlines()[1::2] == [_A, *homolog_rows(_A, "C", 2)]
    # As on the reference, which writes no MSA file for a chain with no rows.
    assert (second["unpairedMsa"], second["pairedMsa"]) == ("", "")
    assert structure.msa_conditioning is not None


@pytest.mark.parametrize("setting", [{"model_checkpoint": "/weights/mine.pt"}, {"dtype": "fp32"}, {"dtype": "fp16"}])
def test_colabfold_refuses_what_the_port_does_not_run(setting):
    with pytest.raises(ValueError, match="not implemented for backend 'colabfold'"):
        Mol1Config(backend="colabfold", **setting)


def test_the_seed_advances_for_each_complex_as_the_reference_worker_advances_it(sent):
    _run(count=2, seed=2**32 - 1)
    assert [call["seed"] for call in sent] == [2**32 - 1, 0]
    assert [call["job"]["modelSeeds"] for call in sent] == [[2**32 - 1], [0]]


def test_worker_passes_every_setting_and_mol1s_own_sampler(monkeypatch):
    """cf-af3 defaults to another sampler, and counts recycles after the first pass."""
    worker, folds = load_colabfold_worker(monkeypatch, "mol1")
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seed": 7,
            "num_samples": 3,
            "num_steps": 50,
            "num_cycles": 4,
        }
    )
    (call,) = folds
    assert call["flags"] == [
        "--seed=7",
        "--recycles=3",
        "--steps=50",
        "--samples=3",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1024",
        "--save-pde",
    ]
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "mol1", "mps:0")


def test_the_best_sample_is_kept_with_mol1s_metrics(sent):
    (structure,) = _run()
    metrics = structure.metrics
    assert (metrics["ranking_score"], metrics["ptm"], metrics["iptm"], metrics["avg_plddt"]) == (
        0.9,
        0.8,
        0.6,
        0.8,
    )  # cf-af3 writes mean_plddt on 0-100
    assert metrics["gpde"] == pytest.approx(2.0)  # the PDE weighted by contact probability
    assert metrics["chain_plddt"] == [0.85, 0.7]  # Mol-1's 0 to 1 scale
    assert metrics["chain_pair_iptm"] == [[0.0, 0.6], [0.6, 0.0]]  # no chain with itself
    assert "pae" not in metrics


def test_pae_matrix_on_request(sent):
    (structure,) = _run(include_pae_matrix=True)
    assert structure.metrics["pae"] == _CONFIDENCES["pae"]
    assert structure.metrics["avg_pae"] == pytest.approx(2.5)


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """Two samples on this machine's colabfold build (cuda on Linux, mps on a Mac), with a SMILES ligand."""
    config = Mol1Config.minimal(backend="colabfold", device="gpu", use_msa=False, num_samples=2)
    chains = [
        Chain(sequence=_A, entity_type="protein"),
        Chain(sequence=_B, entity_type="protein"),
        "CC(=O)Nc1ccc(O)cc1",
    ]
    result = run_mol1_prediction(Mol1Input(complexes=[Complex(chains=chains)]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert_metrics_in_spec(result)
    # The B-factor column is labelled pLDDT, so it holds 0 to 100 values, not 0 to 1.
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_mol1_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions and order.

    Each backend's own featuriser runs on the inputs its worker would get, and the pool of rows it
    builds for the MSA module is compared cell for cell. Mol-1 keeps no paired flags to compare.
    """
    scenarios = {}
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        sp_complex = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        reference_job = complex_to_mol1_json(sp_complex.chains, name)
        _write_msas(reference_job, sp_complex, msas, folder)
        (folder / f"{name}.json").write_text(json.dumps([reference_job]))
        job, _ = colabfold_mol1_job(sp_complex, msas, name, 1)
        (folder / "job.json").write_text(json.dumps(job))
        # The host turns Mol-1's MSA featuriser on whenever MSAs are supplied.
        scenarios[name] = {
            "json": str(folder / f"{name}.json"),
            "use_msa": msas is not None,
            "job": str(folder / "job.json"),
        }

    expected, built = featurised_msa_rows("mol1", "mol1", scenarios, tmp_path)
    for name in scenarios:
        ours = {key: built[name][key] for key in ("rows", "deletions")}
        assert ours == expected[name], name
