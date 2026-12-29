"""tests/structure_prediction_tests/test_protenix_colabfold.py.

Tests for Protenix on the ``colabfold`` backend: its per-backend default model, the job the host
builds, the ``cf-af3`` flags the worker turns its settings into, and Protenix's metrics read back
from the fold's confidences. A real fold is the ``uses_gpu`` test at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    Chain,
    Complex,
    ComplexMSAs,
    ProtenixConfig,
    ProtenixInput,
    run_protenix,
)
from proto_tools.tools.structure_prediction.protenix.protenix import (
    _write_msas_to_batch_json,
    colabfold_protenix_job,
)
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
    monkeypatch.setattr("proto_tools.tools.structure_prediction.protenix.protenix.ToolInstance.dispatch", fake_dispatch)
    return calls


def _run(msas: ComplexMSAs | None = None, **settings):
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in (_A, _B)])
    config = ProtenixConfig(backend="colabfold", use_msa=False, **settings)
    result = run_protenix(ProtenixInput(complexes=[complex_], msas=[msas] if msas else None), config)
    assert result.success, result.errors
    return result.structures[0]


def test_an_unset_model_takes_each_backends_default_and_a_set_one_is_kept():
    assert ProtenixConfig(backend="colabfold").model_name == "protenix-v2"
    assert ProtenixConfig(backend="reference").model_name == "protenix_base_default_v1.0.0"
    assert ProtenixConfig(backend="reference", model_name="protenix-v2").model_name == "protenix-v2"


def test_colabfold_refuses_every_model_but_protenix_v2():
    with pytest.raises(ValueError, match="not implemented for backend 'colabfold'"):
        ProtenixConfig(backend="colabfold", model_name="protenix_tiny_default_v0.5.0")


def test_minimal_runs_on_both_backends():
    """minimal() leaves the model to each backend, so the device tests' minimal config is never refused."""
    assert ProtenixConfig.minimal(backend="colabfold").model_name == "protenix-v2"
    assert ProtenixConfig.minimal(backend="reference").model_name == "protenix_base_default_v1.0.0"


def test_paired_rows_go_in_the_paired_slot_and_a_chain_without_rows_gets_its_query(sent):
    paired = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)])}
    deep = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 3)])}
    _run(ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True))
    first, second = (entry["protein"] for entry in sent[0]["job"]["sequences"])
    assert first["unpairedMsa"].splitlines()[1::2] == [_A, *homolog_rows(_A, "P", 3)]
    assert first["pairedMsa"].splitlines()[1::2] == [_A, *homolog_rows(_A, "C", 2)]
    assert second["unpairedMsa"].splitlines()[1::2] == [_B] and second["pairedMsa"] == ""


def test_each_complex_is_folded_with_its_own_seeds(sent):
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in (_A, _B)])
    run_protenix(
        ProtenixInput(complexes=[complex_, complex_]), ProtenixConfig(backend="colabfold", use_msa=False, seed=9)
    )
    assert [call["seeds"] for call in sent] == [[9], [10]]
    assert [call["job"]["modelSeeds"] for call in sent] == [[9], [10]]


def test_worker_passes_every_setting_and_protenixs_own_sampler(monkeypatch):
    """cf-af3 counts recycles after the first Pairformer pass, so the flag is one lower."""
    worker, folds = load_colabfold_worker(monkeypatch, "protenix")
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seeds": [1, 2],
            "num_pairformer_cycles": 10,
            "num_diffusion_steps": 200,
            "num_diffusion_samples": 5,
        }
    )
    (call,) = folds
    assert call["flags"] == [
        "--seeds=1,2",
        "--recycles=9",
        "--steps=200",
        "--samples=5",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1024",
        "--save-pde",
    ]
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "protenix2", "mps:0")


def test_metrics_are_protenixs_from_the_best_sample(sent):
    metrics = _run(include_pae_matrix=True).metrics
    assert (metrics["ranking_score"], metrics["ptm"]) == (0.9, 0.8)
    assert metrics["avg_plddt"] == 0.8
    assert metrics["chain_plddt"] == [0.85, 0.7]
    assert metrics["chain_pair_iptm"] == [[0.0, 0.6], [0.6, 0.0]]
    assert metrics["gpde"] == 2.0 and metrics["pae"] == _CONFIDENCES["pae"]


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """Two samples of Protenix-v2 on this machine's colabfold build, with a SMILES ligand."""
    config = ProtenixConfig.minimal(backend="colabfold", device="gpu", use_msa=False, num_diffusion_samples=2)
    chains = [
        Chain(sequence=_A, entity_type="protein"),
        Chain(sequence=_B, entity_type="protein"),
        "CC(=O)Nc1ccc(O)cc1",
    ]
    result = run_protenix(ProtenixInput(complexes=[Complex(chains=chains)]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert_metrics_in_spec(result)
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_protenix_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions and order.

    Each backend's own featuriser runs on the inputs its worker would get, and the pool of rows it
    builds for the MSA module is compared cell for cell. Protenix keeps no paired flags to compare.
    """
    scenarios = {}
    config = ProtenixConfig(backend="reference", model_name="protenix-v2")
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        inputs = ProtenixInput(complexes=[complex_], msas=[msas] if msas else None)
        reference_job = inputs.to_json(0, name)
        _write_msas_to_batch_json(reference_job, inputs, config, str(folder))
        (folder / f"{name}.json").write_text(json.dumps(reference_job))
        job, _ = colabfold_protenix_job(complex_, msas, name, [1])
        (folder / "job.json").write_text(json.dumps(job))
        scenarios[name] = {
            "json": str(folder / f"{name}.json"),
            "use_msa": msas is not None,
            "job": str(folder / "job.json"),
        }

    expected, built = featurised_msa_rows("protenix", "protenix2", scenarios, tmp_path)
    for name in scenarios:
        ours = {key: built[name][key] for key in ("rows", "deletions")}
        assert ours == expected[name], name
