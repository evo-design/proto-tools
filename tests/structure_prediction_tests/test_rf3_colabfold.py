"""tests/structure_prediction_tests/test_rf3_colabfold.py.

Tests for RoseTTAFold3 on the ``colabfold`` backend: the job the host builds, the ``cf-af3`` flags
the worker turns its settings into, and RF3's metrics rebuilt from the fold's confidences. A real
fold is the ``uses_gpu`` test at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import Chain, Complex, ComplexMSAs
from proto_tools.tools.structure_prediction.rf3 import RF3Config, RF3Input, run_rf3_prediction
from proto_tools.tools.structure_prediction.rf3.helpers import build_chain_a3m_paths, complex_to_rf3_json
from proto_tools.tools.structure_prediction.rf3.rf3_prediction import colabfold_rf3_job
from tests._structure_fixtures import synthetic_cif
from tests.structure_prediction_tests._colabfold_helpers import (
    allow_mocked_colabfold,
    featurised_msa_rows,
    homolog_rows,
    load_colabfold_worker,
    parity_scenarios,
)

_A, _B = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ"

# Two tokens in chain B, then one in chain A: cf-af3 lists chains in input order, RF3 in sorted order.
_CONFIDENCES = {
    "pae": [[0.0, 1.0, 4.0], [1.0, 0.0, 6.0], [8.0, 2.0, 0.0]],
    "pde": [[0.0, 1.0, 3.0], [1.0, 0.0, 5.0], [3.0, 5.0, 0.0]],
    "contact_probs": [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
    "token_chain_ids": ["B", "B", "A"],
}
_SUMMARY = {
    "chain_ids": ["B", "A"],
    "ptm": 0.5,
    "iptm": 0.4,
    "ranking_score": 0.99,  # AlphaFold 3's score, which RF3 does not use
    "mean_plddt": 80.0,
    "fraction_disordered": 0.9,
    "has_clash": 0.0,
    "chain_ptm": [0.9, 0.7],
    "chain_plddt": [85.0, 70.0],
    "chain_pair_iptm": [[0.9, 0.4], [0.4, 0.7]],
}


@pytest.fixture
def sent(monkeypatch):
    """Answer every dispatch with two samples and record what was sent.

    The second has the higher RF3 ranking score and the lower AlphaFold 3 one.
    """
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        single = len(input_data["job"]["sequences"]) == 1
        better = {**_SUMMARY, "iptm": 0.6, "ranking_score": 0.1}
        confidences, summaries = _CONFIDENCES, (_SUMMARY, better)
        if single:
            confidences = {**_CONFIDENCES, "token_chain_ids": ["A"] * 3}
            summaries = tuple(
                {**summary, "chain_ids": ["A"], "iptm": None, "chain_plddt": [85.0]} for summary in summaries
            )
        return {
            "samples": [
                {"structure": synthetic_cif(["A"] if single else ["A", "B"]), "confidences": confidences, "summary": s}
                for s in summaries
            ]
        }

    allow_mocked_colabfold(monkeypatch)
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.rf3.rf3_prediction.ToolInstance.dispatch", fake_dispatch
    )
    return calls


def _fold(msas: ComplexMSAs | None = None, chains: tuple[str, ...] = (_A, _B), **settings):
    complexes = [Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])]
    config = RF3Config(backend="colabfold", use_msa=False, **settings)
    result = run_rf3_prediction(RF3Input(complexes=complexes, msas=[msas] if msas else None), config)
    assert result.success, result.errors
    return result.structures[0]


def test_every_row_goes_in_the_unpaired_slot(sent):
    """The reference sends each chain's deep rows and pairs by TaxID, which these rows lack."""
    paired = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)]),
    }
    deep = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 4)])}
    structure = _fold(ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True))
    first, second = (next(iter(entry.values())) for entry in sent[0]["job"]["sequences"])
    assert first["unpairedMsa"].splitlines()[1::2] == [_A, *homolog_rows(_A, "P", 4)]
    assert second["unpairedMsa"].splitlines()[1::2] == [_B, *homolog_rows(_B, "C", 2)]
    assert (first["pairedMsa"], second["pairedMsa"]) == ("", "")
    assert structure.msa_conditioning is not None


def test_colabfold_refuses_one_denoising_step():
    with pytest.raises(ValueError, match="not implemented for backend 'colabfold'"):
        RF3Config(backend="colabfold", num_steps=1)


def test_cyclic_chains_reach_the_job_as_cf_af3_reads_them():
    """``cyclic_chains`` must fold a ring on this backend too, not be dropped on the way to the port.

    The reference backend passes the setting to RF3 as a Hydra override; ``cf-af3`` takes it as the
    job's own ``cyclicChains``, naming chains by the same ids :func:`resolve_chain_ids` gives both.
    """
    sp_complex = Complex(chains=[Chain(sequence=_A, entity_type="protein"), Chain(sequence=_B, entity_type="protein")])
    job, _ = colabfold_rf3_job(sp_complex, None, "complex", 1, cyclic_chains=["A"])
    assert job["cyclicChains"] == ["A"]
    assert [next(iter(entry.values()))["id"] for entry in job["sequences"]] == ["A", "B"]
    plain, _ = colabfold_rf3_job(sp_complex, None, "complex", 1)
    assert "cyclicChains" not in plain


def test_worker_passes_every_setting_and_rf3s_own_sampler(monkeypatch):
    """cf-af3 counts recycles after the first pass and steps between noise levels, so both are one lower."""
    worker, folds = load_colabfold_worker(monkeypatch, "rf3")
    worker.dispatch(
        {"job": {}, "device": "mps:0", "seed": 7, "n_recycles": 10, "diffusion_batch_size": 3, "num_steps": 50}
    )
    (call,) = folds
    assert call["flags"] == [
        "--seed=7",
        "--recycles=9",
        "--steps=49",
        "--samples=3",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1024",
        "--save-pde",
    ]
    assert call["server_flags"] == ("--msa-draw=pass",)
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "rosettafold3", "mps:0")


def test_the_best_sample_is_kept_by_rf3s_ranking_score_with_rf3s_metrics(sent):
    structure = _fold()
    metrics = structure.metrics
    assert metrics["iptm"] == 0.6  # the sample cf-af3 ranks lower
    assert metrics["ranking_score"] == pytest.approx(0.8 * 0.6 + 0.2 * 0.5)  # no disorder term
    assert metrics["avg_plddt"] == 0.8
    assert metrics["chain_plddt"] == [0.7, 0.85]  # each chain's pLDDT on 0 to 1, chains sorted
    assert metrics["avg_pae"] == pytest.approx(22 / 9, abs=1e-4)
    assert metrics["pde"] == pytest.approx(2.0)
    # Both directions between the chains: PAE 4, 6, 8, 2 and PDE 3, 5, 3, 5.
    assert metrics["chain_pair_pae"] == [[0.0, 5.0], [5.0, 0.0]]
    assert metrics["chain_pair_pae_min"] == [[0.0, 2.0], [2.0, 0.0]]
    assert metrics["chain_pair_pde"] == [[0.0, 4.0], [4.0, 0.0]]
    assert metrics["chain_pair_pde_min"] == [[0.0, 3.0], [3.0, 0.0]]
    assert structure.b_factor_type.value == "pLDDT"


def test_a_single_chain_has_no_iptm_or_chain_pairs(sent):
    metrics = _fold(chains=(_A,)).metrics
    assert "iptm" not in metrics
    assert metrics["ranking_score"] == pytest.approx(0.2 * 0.5)  # RF3 counts a single chain's ipTM as 0
    assert metrics["chain_pair_pae"] == [] and metrics["chain_pair_pde_min"] == []


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """Two samples on this machine's colabfold build (cuda on Linux, mps on a Mac), with a SMILES ligand."""
    config = RF3Config.minimal(backend="colabfold", device="gpu", use_msa=False, diffusion_batch_size=2)
    chains = [
        Chain(sequence=_A, entity_type="protein"),
        Chain(sequence=_B, entity_type="protein"),
        "CC(=O)Nc1ccc(O)cc1",
    ]
    result = run_rf3_prediction(RF3Input(complexes=[Complex(chains=chains)]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    # The B-factor column is labelled pLDDT, so it holds 0 to 100 values, not RF3's 0 to 1.
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_rf3_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions and order.

    Each backend's own featuriser runs on the inputs its worker would get, and the pool of rows it
    builds for the MSA module is compared cell for cell. RF3 keeps no paired flags to compare.
    """
    scenarios = {}
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        sp_complex = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        paths, _ = build_chain_a3m_paths(sp_complex, msas, str(folder))
        (folder / f"{name}.json").write_text(complex_to_rf3_json(sp_complex.chains, name, chain_msa_paths=paths))
        job, _ = colabfold_rf3_job(sp_complex, msas, name, 1)
        (folder / "job.json").write_text(json.dumps(job))
        scenarios[name] = {"json": str(folder / f"{name}.json"), "job": str(folder / "job.json")}

    expected, built = featurised_msa_rows("rf3", "rosettafold3", scenarios, tmp_path)
    for name in scenarios:
        ours = {key: built[name][key] for key in ("rows", "deletions")}
        assert ours == expected[name], name
