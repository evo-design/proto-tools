"""tests/structure_prediction_tests/test_af3_colabfold.py.

Tests for AlphaFold 3 on the ``colabfold`` backend: the job the host builds, the ``cf-af3`` flags the
worker turns its settings into, and AlphaFold 3's metrics read back from the fold's confidences. A
real fold is the ``uses_gpu`` test at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    AlphaFold3Config,
    AlphaFold3Input,
    Chain,
    Complex,
    ComplexMSAs,
    run_alphafold3,
)
from proto_tools.tools.structure_prediction.alphafold3.alphafold3 import _assign_msas_to_input_json, _inline_msas
from proto_tools.tools.structure_prediction.prediction_job import complex_to_af3_json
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

_CONFIDENCES = {"pae": [[1.0, 2.0], [3.0, 4.0]], "atom_plddts": [90.0, 70.0, 50.0]}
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
    """Answer every dispatch with two samples of a two-chain fold, the second ranked higher, and record what was sent."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        better = {**_SUMMARY, "ranking_score": 0.9, "ptm": 0.8}
        return {
            "samples": [
                {"structure": synthetic_cif(["A", "B"]), "confidences": _CONFIDENCES, "summary": summary}
                for summary in (_SUMMARY, better)
            ]
        }

    allow_mocked_colabfold(monkeypatch)
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.alphafold3.alphafold3.ToolInstance.dispatch", fake_dispatch
    )
    return calls


def _fold(config: AlphaFold3Config, msas: ComplexMSAs | None = None, chains: tuple[str, ...] = (_A, _B)):
    complexes = [Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])]
    result = run_alphafold3(AlphaFold3Input(complexes=complexes, msas=[msas] if msas else None), config)
    assert result.success, result.errors
    return result.structures[0]


def _slots(call: dict) -> list[tuple[list[str], list[str]]]:
    """Each chain's (unpaired, paired) sequence rows in a sent job."""
    entries = [next(iter(entry.values())) for entry in call["job"]["sequences"]]
    return [(entry["unpairedMsa"].splitlines()[1::2], entry["pairedMsa"].splitlines()[1::2]) for entry in entries]


def test_paired_rows_go_in_the_paired_slot_and_deep_rows_in_the_unpaired(sent):
    paired = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)]),
    }
    deep = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 4)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "P", 3)]),
    }
    structure = _fold(
        AlphaFold3Config(backend="colabfold"), ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True)
    )
    assert _slots(sent[0]) == [
        ([_A, *homolog_rows(_A, "P", 4)], [_A, *homolog_rows(_A, "C", 2)]),
        ([_B, *homolog_rows(_B, "P", 3)], [_B, *homolog_rows(_B, "C", 2)]),
    ]
    assert structure.msa_conditioning is not None


def test_a_homodimers_paired_rows_are_not_paired(sent):
    """AlphaFold 3 pairs only across distinct sequences, so the rows go in the unpaired slot alone."""
    rows = MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)])
    _fold(AlphaFold3Config(backend="colabfold"), ComplexMSAs(per_chain={0: rows, 1: rows}, paired=True), (_A, _A))
    assert _slots(sent[0]) == [([_A, *homolog_rows(_A, "C", 2)], [])] * 2


def test_a_ligand_needs_a_ccd_code_as_on_the_reference(sent):
    complexes = [Complex(chains=[Chain(sequence=_A, entity_type="protein"), "CC(=O)Nc1ccc(O)cc1C#N"])]
    with pytest.raises(ValueError, match="AlphaFold3 requires CCD codes for ligands"):
        run_alphafold3(AlphaFold3Input(complexes=complexes), AlphaFold3Config(backend="colabfold", use_msa=False))


@pytest.mark.parametrize("setting", [{"sif_path": "/images/af3.sif"}, {"output_dir": "/results/run"}])
def test_colabfold_refuses_the_references_image_and_output_folder(setting):
    with pytest.raises(ValueError, match="is not implemented for backend 'colabfold'"):
        AlphaFold3Config(backend="colabfold", **setting)


def test_each_complex_gets_its_own_seeds(sent):
    """As on the reference: one seed for each entry of ``seeds``, shifted for each complex."""
    complexes = [Complex(chains=[Chain(sequence=_A, entity_type="protein")])] * 2
    run_alphafold3(AlphaFold3Input(complexes=complexes), AlphaFold3Config(backend="colabfold", use_msa=False, seed=5))
    assert [call["seeds"] for call in sent] == [[5], [6]]
    assert [call["job"]["modelSeeds"] for call in sent] == [[5], [6]]


def test_worker_passes_every_setting_and_alphafold3s_own_sampler(monkeypatch):
    """cf-af3 defaults to another sampler and MSA draw; the parameters download only with their terms accepted."""
    worker, folds = load_colabfold_worker(monkeypatch, "alphafold3")
    worker.dispatch({"job": {}, "device": "mps:0", "seeds": [7, 8], "num_recycles": 4, "num_diffusion_samples": 3})
    (call,) = folds
    assert call["flags"] == [
        "--seeds=7,8",
        "--recycles=4",
        "--steps=200",
        "--samples=3",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1024",
    ]
    assert call["server_flags"] == ("--accept-model-terms=alphafold3", "--msa-draw=pass")
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "af3", "mps:0")


def test_the_best_sample_of_every_seed_is_kept_with_alphafold3s_metrics(sent):
    metrics = _fold(AlphaFold3Config(backend="colabfold", use_msa=False)).metrics
    assert (metrics["ranking_score"], metrics["ptm"], metrics["iptm"]) == (0.9, 0.8, 0.6)
    assert metrics["avg_plddt"] == pytest.approx(70.0)  # the mean over atoms, on AlphaFold 3's 0 to 100 scale
    assert metrics["avg_pae"] == pytest.approx(2.5)
    assert metrics["chain_pair_iptm"] == _SUMMARY["chain_pair_iptm"]
    assert "pae" not in metrics


def test_pae_matrix_on_request(sent):
    metrics = _fold(AlphaFold3Config(backend="colabfold", use_msa=False, include_pae_matrix=True)).metrics
    assert metrics["pae"] == _CONFIDENCES["pae"]


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """Two seeds on this machine's colabfold build (cuda on Linux, mps on a Mac), with a CCD ligand."""
    config = AlphaFold3Config.minimal(backend="colabfold", device="gpu", use_msa=False, seeds=[0, 0])
    complexes = [Complex(chains=[Chain(sequence=_A, entity_type="protein"), Chain(sequence=_B, entity_type="protein")])]
    result = run_alphafold3(AlphaFold3Input(complexes=complexes), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert_metrics_in_spec(result)
    # The B-factor column is labelled pLDDT, so it holds 0 to 100 values, not 0 to 1.
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_alphafold3_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions and order.

    Each backend's own featuriser runs on the inputs its worker would get, and the rows it builds for
    the MSA module are compared cell for cell. AlphaFold 3 keeps no paired flags to compare.
    """
    scenarios = {}
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        folder.mkdir()
        sp_complex = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        reference_job = complex_to_af3_json(sp_complex, name, [1])
        if msas is not None:
            _assign_msas_to_input_json(
                reference_job, msas.per_chain, msas.unpaired_per_chain, msas.paired, sp_complex, str(folder)
            )
        (folder / f"{name}.json").write_text(json.dumps(reference_job))
        job = complex_to_af3_json(sp_complex, name, [1])
        _inline_msas(job, sp_complex, msas)
        (folder / "job.json").write_text(json.dumps(job))
        scenarios[name] = {"json": str(folder / f"{name}.json"), "job": str(folder / "job.json")}

    expected, built = featurised_msa_rows("alphafold3", "alphafold3", scenarios, tmp_path)
    for name in scenarios:
        ours = {key: built[name][key] for key in ("rows", "deletions")}
        if name == "all_gap_paired_row":
            # cf-af3 moves a paired row that is all gaps in one chain below the other paired rows. Every
            # trunk pass draws its rows from the pool at random, so the pool's order below the query is not read.
            ours, theirs = (
                {key: [rows[key][0], *sorted(rows[key][1:])] for key in ("rows", "deletions")}
                for rows in (ours, expected[name])
            )
            assert ours == theirs, name
            continue
        assert ours == expected[name], name
