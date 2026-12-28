"""tests/structure_prediction_tests/test_chai1_colabfold.py.

Tests for Chai-1 on the ``colabfold`` backend: the job the host builds, the ``cf-af3`` flags the
worker turns its settings into, and chai-lab's score rebuilt from the fold. A real fold is the
``uses_gpu`` test at the end.
"""

from __future__ import annotations

import json

import pytest

from proto_tools.entities.ligands import Fragment
from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import Chai1Config, Chai1Input, Chain, Complex, ComplexMSAs, run_chai1
from proto_tools.tools.structure_prediction.chai1.chai1 import (
    _chai1_structure_scores,
    chai1_chain_msas,
    colabfold_chai1_job,
)
from proto_tools.tools.structure_prediction.chai1.helpers import (
    GlycosidicBond,
    complex_to_fasta,
    glycan_sugars_and_bonds,
    write_msa_pqt,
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


def _unpaired(entry: dict) -> list[str]:
    return entry["protein"]["unpairedMsa"].splitlines()


def test_a_pairing_chain_sends_its_keyed_rows_as_paired_and_its_depth_under_the_query():
    """Rows other than the query carry a UniRef header, which cf-af3 tags as chai-lab's uniref90 source."""
    paired = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 2)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)]),
    }
    deep = {0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "P", 3)])}
    complex_ = Complex(chains=[Chain(sequence=_A, entity_type="protein"), Chain(sequence=_B, entity_type="protein")])
    job, sent = colabfold_chai1_job(
        complex_, ComplexMSAs(per_chain=paired, unpaired_per_chain=deep, paired=True), "x", [1]
    )
    first, second = job["sequences"]
    assert first["protein"]["pairedMsa"].splitlines() == [
        ">query",
        _A,
        ">UniRef1",
        homolog_rows(_A, "C", 2)[0],
        ">UniRef2",
        homolog_rows(_A, "C", 2)[1],
    ]
    assert _unpaired(first)[1::2] == [_A, *homolog_rows(_A, "P", 3)]
    assert _unpaired(second)[1::2] == [_B]
    assert sent[0].paired and sent[1].paired


def test_a_chain_that_does_not_pair_sends_every_row_unpaired():
    msas = ComplexMSAs(per_chain={0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 3)])})
    job, sent = colabfold_chai1_job(Complex(chains=[Chain(sequence=_A, entity_type="protein")]), msas, "x", [1])
    (entry,) = job["sequences"]
    assert _unpaired(entry)[1::2] == [_A, *homolog_rows(_A, "C", 3)]
    assert entry["protein"]["pairedMsa"] == "" and not sent[0].paired


def test_identical_chains_share_one_alignment_as_chai_lab_reads_one_per_sequence():
    """chai-lab looks a chain's alignment up by its sequence, so the last chain written for it wins."""
    msas = ComplexMSAs(
        per_chain={
            0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 1)]),
            1: MSA(aligned_sequences=[_A, *homolog_rows(_A, "D", 2)]),
        }
    )
    complex_ = Complex(chains=[Chain(sequence=_A, entity_type="protein")] * 2)
    rows = chai1_chain_msas(complex_, msas)
    assert rows[0] == rows[1] and rows[0].rows == [_A, *homolog_rows(_A, "D", 2)]


@pytest.mark.parametrize(
    ("glycan", "sugars", "bonds"),
    [
        ("MAN(6-1 FUC)(4-1 MAN)", ["MAN", "FUC", "MAN"], [(0, 1, "O6", "C1"), (0, 2, "O4", "C1")]),
        ("NAG(4-1 NAG(4-1 BMA))", ["NAG", "NAG", "BMA"], [(0, 1, "O4", "C1"), (1, 2, "O4", "C1")]),
    ],
)
def test_glycan_strings_parse_as_chai_lab_parses_them(glycan, sugars, bonds):
    assert glycan_sugars_and_bonds(glycan) == (sugars, [GlycosidicBond(*bond) for bond in bonds])


@pytest.mark.parametrize("glycan", ["MAN(6-1 FUC", "MAN(6-1 FU)", "6-1 MAN"])
def test_a_malformed_glycan_is_refused(glycan):
    with pytest.raises(ValueError, match="Invalid glycan string"):
        glycan_sugars_and_bonds(glycan)


def test_ligands_go_by_smiles_and_a_glycan_as_bonded_sugars():
    complex_ = Complex(
        chains=[
            Chain(sequence=_A, entity_type="protein"),
            Fragment(ccd_code="ATP"),
            Chain(sequence="NAG(4-1 NAG)", entity_type="glycan"),
        ]
    )
    job, _ = colabfold_chai1_job(complex_, None, "x", [1])
    _, ligand, glycan = job["sequences"]
    assert set(ligand["ligand"]) == {"id", "smiles"}
    assert glycan == {"ligand": {"id": "C", "ccdCodes": ["NAG", "NAG"]}}
    assert job["bondedAtomPairs"] == [[["C", 1, "O4"], ["C", 2, "C1"]]]


@pytest.mark.parametrize(
    "setting", [{"use_esm_embeddings": False}, {"num_trunk_recycles": 0}, {"recycle_msa_subsample": 1}]
)
def test_colabfold_refuses_what_the_port_does_not_run(setting):
    with pytest.raises(ValueError, match="not implemented for backend 'colabfold'"):
        Chai1Config(backend="colabfold", **setting)


def test_worker_passes_every_setting_and_chai_labs_own_sampler(monkeypatch):
    """Recycles count trunk passes for Chai-1 on both backends, so the count passes unchanged."""
    worker, folds = load_colabfold_worker(monkeypatch, "chai1")
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seeds": [7, 8],
            "num_trunk_recycles": 3,
            "num_diffn_timesteps": 200,
            "num_diffn_samples": 5,
        }
    )
    (call,) = folds
    assert call["flags"] == [
        "--seeds=7,8",
        "--recycles=3",
        "--steps=200",
        "--samples=5",
        "--chai-second-order",
        "--update=euler",
        "--schedule=karras",
        "--max-msa=1024",
    ]
    assert (call["binary"], call["model"], call["device"]) == ("cf-af3", "chai1", "mps:0")


def _two_chain_cif(offset: float) -> str:
    """Two one-glycine chains, the second ``offset`` Angstrom along x from the first, pLDDT 80 and 60."""
    cif = synthetic_cif(["A", "B"])
    lines = []
    for line in cif.splitlines():
        fields = line.split()
        if len(fields) > 13 and fields[0] == "ATOM":
            x = float(fields[10]) % 100.0 + (offset if fields[6] == "B" else 0.0)
            fields[10], fields[14] = f"{x:.3f}", "80.0" if fields[6] == "A" else "60.0"
        lines.append(" ".join(fields) if len(fields) > 13 and fields[0] == "ATOM" else line)
    return "\n".join(lines) + "\n"


def test_chai1_scores_follow_chai_lab_token_plddt_and_clash_test():
    """A glycine is one token, and two chains whose every atom overlaps clash (ratio of atoms 1.0, over 0.5)."""
    assert _chai1_structure_scores(_two_chain_cif(50.0)) == (pytest.approx(0.7), False)
    assert _chai1_structure_scores(_two_chain_cif(0.0))[1] is True


def test_the_best_sample_is_kept_by_chai_labs_score(monkeypatch):
    """cf-af3 ranks by AlphaFold 3's score; the host keeps the sample chai-lab's own score ranks first."""

    def sample(cif, ptm, iptm, ranking):
        return {
            "structure": cif,
            "confidences": {"pae": [[0.0, 2.0], [2.0, 0.0]]},
            "summary": {"ptm": ptm, "iptm": iptm, "ranking_score": ranking},
        }

    def fake_dispatch(toolkit, input_data, **kwargs):
        return {
            "samples": [
                sample(_two_chain_cif(50.0), 0.5, 0.4, 0.9),
                sample(_two_chain_cif(50.0), 0.6, 0.7, 0.1),
                sample(_two_chain_cif(0.0), 0.9, 0.9, 0.99),
            ]
        }

    allow_mocked_colabfold(monkeypatch)
    monkeypatch.setattr("proto_tools.tools.structure_prediction.chai1.chai1.ToolInstance.dispatch", fake_dispatch)
    complex_ = Complex(chains=[Chain(sequence="G", entity_type="protein"), Chain(sequence="G", entity_type="protein")])
    result = run_chai1(Chai1Input(complexes=[complex_]), Chai1Config(backend="colabfold", use_msa=False))
    assert result.success, result.errors
    metrics = result.structures[0].metrics
    assert (metrics["ptm"], metrics["iptm"]) == (0.6, 0.7)  # the clashing sample scores 0.9 - 100
    assert metrics["confidence_score"] == pytest.approx(0.2 * 0.6 + 0.8 * 0.7)
    assert (metrics["avg_plddt"], metrics["avg_pae"]) == (pytest.approx(0.7), 1.0)


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """Two trunk samples of two diffusion samples on this machine's colabfold build, with a ligand and a glycan."""
    config = Chai1Config.minimal(
        backend="colabfold", device="gpu", use_msa=False, num_trunk_samples=2, num_diffn_samples=2
    )
    chains = [
        Chain(sequence=_A, entity_type="protein"),
        Chain(sequence=_B, entity_type="protein"),
        "CC(=O)Nc1ccc(O)cc1",
        Chain(sequence="NAG(4-1 NAG)", entity_type="glycan"),
    ]
    result = run_chai1(Chai1Input(complexes=[Complex(chains=chains)]), config)
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert_metrics_in_spec(result)
    b_factors = [atom.b_iso for model in structure.gemmi_struct for chain in model for res in chain for atom in res]
    assert min(b_factors) >= 0.0 and 1.0 < max(b_factors) <= 100.0


# ── Feature parity with the reference ───────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference", "colabfold")
def test_chai1_msa_rows_match_the_reference(tmp_path):
    """Both backends hand the model the same MSA rows: residues, deletions, masks, pairing, sources and order.

    Each backend's own featuriser runs on the inputs its worker would get: chai-lab on the FASTA and
    ``.aligned.pqt`` files the reference writes (no directory when there are none, as the worker
    passes), ``cf-af3`` on the job. The rows are compared cell for cell.
    """
    scenarios = {}
    for name, (sequences, msas) in parity_scenarios().items():
        folder = tmp_path / name
        (folder / "msas").mkdir(parents=True)
        complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in sequences])
        chain_msas = chai1_chain_msas(complex_, msas)
        for msa in chain_msas.values():
            keys = [str(i) for i in range(msa.paired_rows)] + [""] * (len(msa.rows) - msa.paired_rows)
            write_msa_pqt(
                msa.rows,
                str(folder / "msas" / f"{msa.sequence_hash}.aligned.pqt"),
                comments=msa.ids,
                pairing_keys=keys if msa.paired_rows else None,
            )
        (folder / "input.fasta").write_text(complex_to_fasta(complex_.chains))
        job, _ = colabfold_chai1_job(complex_, msas, name, [1])
        (folder / "job.json").write_text(json.dumps(job))
        scenarios[name] = {
            "fasta": str(folder / "input.fasta"),
            "msa_dir": str(folder / "msas") if chain_msas else None,
            "job": str(folder / "job.json"),
        }

    expected, built = featurised_msa_rows("chai1", "chai1", scenarios, tmp_path)
    lengths = {name: [len(sequence) for sequence in sequences] for name, (sequences, _) in parity_scenarios().items()}
    for name in scenarios:
        # cf-af3 stores no source tensor for a job without MSA rows
        ours = {key: built[name].get(key, []) for key in ("rows", "deletions", "masks", "paired", "sources")}
        theirs = (
            _masked_all_gap_chains(expected[name], lengths[name]) if name == "all_gap_paired_row" else expected[name]
        )
        assert ours == theirs, name


def _masked_all_gap_chains(rows: dict[str, list], lengths: list[int]) -> dict[str, list]:
    """Return chai-lab's rows as cf-af3 builds them when a homolog row is all gaps in one chain.

    cf-af3 drops that chain's entry, so the row loses its partner: the chain's cells are masked (no
    pairing, no source) and the row goes below the others.
    """
    starts = [sum(lengths[:index]) for index in range(len(lengths))]
    spans = [range(start, start + length) for start, length in zip(starts, lengths, strict=True)]
    kept, moved = [0], []
    out = {key: [list(row) if key != "rows" else row for row in values] for key, values in rows.items()}
    for index in range(1, len(out["rows"])):
        gaps = [span for span in spans if all(out["rows"][index][at] == "-" for at in span)]
        for at in (at for span in gaps for at in span):
            out["masks"][index][at] = out["paired"][index][at] = out["deletions"][index][at] = 0
            out["sources"][index][at] = 4
        (moved if gaps else kept).append(index)
    return {key: [values[index] for index in kept + moved] for key, values in out.items()}
