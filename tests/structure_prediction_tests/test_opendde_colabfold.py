"""tests/structure_prediction_tests/test_opendde_colabfold.py.

Tests for OpenDDE and OpenDDE-v2 on the ``colabfold`` backend: the job the host builds, the
``cf-af3`` flags the workers turn its settings into, and OpenDDE's metrics read back from the fold's
confidences. Real folds are the ``uses_gpu`` tests at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import Chain, Complex, ComplexMSAs
from proto_tools.tools.structure_prediction.opendde import OpenDDEConfig, OpenDDEInput, run_opendde
from proto_tools.tools.structure_prediction.opendde.helpers import (
    build_chain_msa_paths,
    colabfold_opendde_job,
    complex_to_opendde_json,
)
from proto_tools.tools.structure_prediction.opendde_v2 import (
    OpenDDEV2Config,
    OpenDDEV2Input,
    run_opendde_v2_prediction,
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

_TOOLKITS = {
    "opendde": (run_opendde, OpenDDEInput, OpenDDEConfig),
    "opendde_v2": (run_opendde_v2_prediction, OpenDDEV2Input, OpenDDEV2Config),
}
_toolkits = pytest.mark.parametrize("toolkit", list(_TOOLKITS))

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
        calls.append({"toolkit": toolkit, **input_data})
        chains = ["A", "B"][: len(input_data["job"]["sequences"])]
        # cf-af3 rounds the score in both summaries to the same 0.65; its ranking CSV, which
        # colabfold.fold reads into "ranking_score", is all that tells the two samples apart.
        better = {**_SUMMARY, "ptm": 0.8, "iptm": 0.6 if len(chains) > 1 else None}
        return {
            "samples": [
                {
                    "structure": synthetic_cif(chains),
                    "confidences": _CONFIDENCES,
                    "summary": summary,
                    "ranking_score": score,
                }
                for summary, score in ((_SUMMARY, 0.65), (better, 0.9))
            ]
        }

    allow_mocked_colabfold(monkeypatch)
    monkeypatch.setattr("proto_tools.tools.structure_prediction.opendde.helpers.ToolInstance.dispatch", fake_dispatch)
    return calls


def _fold(toolkit: str, msas: ComplexMSAs | None = None, chains: tuple[str, ...] = (_A, _B), **settings):
    run, input_class, config_class = _TOOLKITS[toolkit]
    complexes = [Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])]
    config = config_class(backend="colabfold", use_msa=False, **settings)
    result = run(input_class(complexes=complexes, msas=[msas] if msas else None), config)
    assert result.success, result.errors
    return result.structures[0]


def _slots(call: dict) -> list[tuple[list[str], list[str]]]:
    """Each chain's (unpaired, paired) sequence rows in a sent job."""
    entries = [next(iter(entry.values())) for entry in call["job"]["sequences"]]
    return [(entry["unpairedMsa"].splitlines()[1::2], entry["pairedMsa"].splitlines()[1::2]) for entry in entries]


@_toolkits
def test_paired_rows_go_in_the_paired_slot_and_deep_rows_in_the_unpaired(sent, toolkit):
    paired = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)]),
    }
    deep = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 4)])}
    structure = _fold(toolkit, ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True))
    (call,) = sent
    assert call["toolkit"] == toolkit
    assert _slots(call) == [
        ([_A, *homolog_rows(_A, "P", 4)], [_A, *homolog_rows(_A, "C", 2)]),
        # Without deep rows of its own, a chain's unpaired slot repeats its paired rows.
        ([_B, *homolog_rows(_B, "C", 2)], [_B, *homolog_rows(_B, "C", 2)]),
    ]
    assert structure.msa_conditioning is not None


def test_a_chain_without_rows_gets_its_query_alone(sent):
    """As on the reference, where a chain with no MSA file would send OpenDDE to its own search."""
    _fold("opendde", ComplexMSAs(per_chain={0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)])}))
    assert _slots(sent[0]) == [([_A, *homolog_rows(_A, "C", 2)], []), ([_B], [])]


@pytest.mark.parametrize(
    ("toolkit", "setting"),
    [
        ("opendde", {"model_checkpoint": "opendde_abag"}),
        ("opendde", {"model_checkpoint": "/weights/mine.pt"}),
        ("opendde", {"use_template": True}),
        ("opendde", {"use_rna_msa": True}),
        ("opendde", {"atom_confidence": False}),
        ("opendde_v2", {"model_checkpoint": "opendde_v2_co"}),
    ],
)
def test_colabfold_refuses_what_the_port_does_not_run(toolkit, setting):
    with pytest.raises(ValueError, match="not implemented for backend 'colabfold'"):
        _TOOLKITS[toolkit][2](backend="colabfold", **setting)


@_toolkits
def test_worker_passes_every_setting_and_openddes_own_sampler(monkeypatch, toolkit):
    """cf-af3 defaults to another sampler and MSA draw, and counts recycles after the first pass."""
    worker, folds = load_colabfold_worker(monkeypatch, toolkit)
    worker.dispatch({"job": {}, "device": "mps:0", "seed": 7, "num_samples": 3, "num_steps": 50, "num_cycles": 4})
    (call,) = folds
    assert call["flags"] == [
        "--seed=7",
        "--recycles=3",
        "--steps=50",
        "--samples=3",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1280",
        "--save-pde",
    ]
    assert call["server_flags"] == ("--msa-draw=pass",)
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", toolkit, "mps:0")


@_toolkits
def test_the_best_sample_is_kept_with_openddes_metrics(sent, toolkit):
    metrics = _fold(toolkit).metrics
    assert (metrics["ranking_score"], metrics["ptm"], metrics["iptm"]) == (0.9, 0.8, 0.6)
    assert metrics["avg_plddt"] == 0.8  # cf-af3 writes mean_plddt on 0-100
    assert metrics["gpde"] == pytest.approx(2.0)  # the PDE weighted by contact probability
    assert metrics["has_clash"] is False
    assert "pae" not in metrics and "avg_pae" not in metrics


def test_a_single_chain_reports_zero_iptm_and_pae_on_request(sent):
    metrics = _fold("opendde", chains=(_A,), include_pae_matrix=True).metrics
    assert metrics["iptm"] == 0.0
    assert metrics["pae"] == _CONFIDENCES["pae"]
    assert metrics["avg_pae"] == pytest.approx(2.5)


@_toolkits
@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold(toolkit):
    """Two samples on this machine's colabfold build (cuda on Linux, mps on a Mac), with a SMILES ligand."""
    run, input_class, config_class = _TOOLKITS[toolkit]
    config = config_class.minimal(backend="colabfold", device="gpu", use_msa=False, num_samples=2)
    chains = [
        Chain(sequence=_A, entity_type="protein"),
        Chain(sequence=_B, entity_type="protein"),
        "CC(=O)Nc1ccc(O)cc1",
    ]
    result = run(input_class(complexes=[Complex(chains=chains)]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert_metrics_in_spec(result)
    # The B-factor column is labelled pLDDT, so it holds 0 to 100 values, not 0 to 1.
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@_toolkits
@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_opendde_msa_rows_match_the_reference(tmp_path, toolkit):
    """Both backends hand the model the same MSA rows: residues, deletions and order.

    Each backend's own featuriser runs on the inputs its worker would get, and the pool of rows it
    builds for the MSA module is compared cell for cell. OpenDDE keeps no paired flags to compare.
    """
    scenarios = {}
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        sp_complex = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        unpaired, paired, _ = build_chain_msa_paths(sp_complex, msas, str(folder))
        reference_job = complex_to_opendde_json(
            sp_complex.chains, name, [1], chain_msa_paths=unpaired, chain_paired_msa_paths=paired
        )
        (folder / f"{name}.json").write_text(json.dumps([reference_job]))
        job, _ = colabfold_opendde_job(sp_complex, msas, name, 1)
        (folder / "job.json").write_text(json.dumps(job))
        scenarios[name] = {
            "json": str(folder / f"{name}.json"),
            "use_msa": bool(unpaired or paired),
            "job": str(folder / "job.json"),
        }

    expected, built = featurised_msa_rows(toolkit, toolkit, scenarios, tmp_path, reference_check="opendde")
    for name in scenarios:
        ours = {key: built[name][key] for key in ("rows", "deletions")}
        assert ours == expected[name], name
