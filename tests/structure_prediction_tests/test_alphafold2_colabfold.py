"""tests/structure_prediction_tests/test_alphafold2_colabfold.py.

Tests for AlphaFold2 on the ``colabfold`` backend: the alignment files the host writes for
``cf-af2``, the flags the worker turns its settings into, which parameter set's fold is kept, and
AlphaFold2's metrics read back from the fold's confidences. A real fold is the ``uses_gpu`` test at
the end.
"""

from __future__ import annotations

import pytest

from proto_tools.entities.msa import MSA
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    AlphaFold2Config,
    AlphaFold2Input,
    Chain,
    Complex,
    ComplexMSAs,
    run_alphafold2,
)
from proto_tools.tools.structure_prediction.alphafold2.alphafold2 import _run_on_colabfold, ranking_score
from tests._structure_fixtures import biopython_pdb, synthetic_cif
from tests.structure_prediction_tests._colabfold_helpers import homolog_rows, load_colabfold_worker

_A, _B, _C = "GWSTELEKHREELKEFLKK", "MKTAYIAKQRQ", "HHEEWWQQLLNN"

_CONFIDENCES = {"pae": [[1.0, 2.0, 3.0]] * 3}
_SUMMARY = {
    "ptm": 0.7,
    "iptm": 0.6,
    "mean_plddt": 80.0,
    "chain_ptm": [0.9, 0.7],
    "chain_plddt": [85.0, 70.0],
    "chain_pair_iptm": [[0.9, 0.6], [0.6, 0.7]],
}


def _summary(**overrides: float) -> dict:
    return {**_SUMMARY, **overrides}


@pytest.fixture
def sent(monkeypatch):
    """Answer every dispatch with one fold per active parameter set, and record what was sent."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append(input_data)
        structure = biopython_pdb(synthetic_cif(["A", "B"]))
        samples = [
            {"structure": structure, "confidences": _CONFIDENCES, "summary": _SUMMARY}
            for _ in input_data["active_models"]
        ]
        return {"samples": samples}

    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.alphafold2.alphafold2.ToolInstance.dispatch", fake_dispatch
    )
    return calls


def _fold(
    config: AlphaFold2Config,
    msas: ComplexMSAs | None = None,
    chains: tuple[str, ...] = (_A, _B),
    seed: int = 7,
):
    complex_ = Complex(chains=[Chain(sequence=sequence, entity_type="protein") for sequence in chains])
    return _run_on_colabfold(config, complex_, msas, None, seed)


def _rows(text: str) -> list[str]:
    """The sequence rows of an A3M text, headers dropped."""
    return text.splitlines()[1::2]


# ── The alignment files cf-af2 reads ────────────────────────────────────────


def test_one_a3m_path_per_chain_each_querying_its_own_sequence(sent):
    """cf-af2 throws unless --a3m names exactly one file per chain, each whose query row is that chain's."""
    msas = ComplexMSAs(
        per_chain={
            0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 3)]),
            1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 2)]),
        }
    )
    _fold(AlphaFold2Config(backend="colabfold"), msas)
    (call,) = sent
    assert [_rows(text)[0] for text in call["a3m"]] == [_A, _B]
    assert [len(_rows(text)) for text in call["a3m"]] == [4, 3]
    assert call["paired_a3m"] == []


def test_a_chain_without_rows_takes_its_query_alone(sent):
    """A bundle covering one chain still has to produce a file for the other, or the port refuses the fold."""
    _fold(
        AlphaFold2Config(backend="colabfold"),
        ComplexMSAs(per_chain={0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 3)])}),
    )
    (call,) = sent
    assert len(call["a3m"]) == 2
    assert _rows(call["a3m"][1]) == [_B]


def test_a_chain_the_paired_block_misses_still_sends_a_paired_query_row(sent):
    """An empty --paired-a3m entry reaches ``parseA3m("")`` in the port, which throws rather than refusing.

    ``af2_export.h:459`` inserts every chain into ``pairedBySequence`` as soon as one entry is
    non-empty, and ``search.h:401`` then parses each one. A chain the bundle does not cover sends
    its query row alone instead, which ``mergeRowAlignedChainA3ms`` gap-pads beneath
    (``msa.h:124``), as the reference gap-pads that chain into its block-diagonal stack.
    """
    paired = {
        0: MSA(aligned_sequences=[_A, *homolog_rows(_A, "C", 3)]),
        1: MSA(aligned_sequences=[_B, *homolog_rows(_B, "C", 3)]),
    }
    structure = _fold(
        AlphaFold2Config(backend="colabfold"),
        ComplexMSAs(per_chain=paired, paired=True),
        chains=(_A, _B, _C),
    )
    (call,) = sent
    assert len(call["paired_a3m"]) == 3
    assert all(text.strip() for text in call["paired_a3m"]), "an empty entry makes the port throw"
    assert _rows(call["paired_a3m"][2]) == [_C]
    assert _rows(call["a3m"][2]) == [_C]
    assert structure.msa_conditioning.chains[2].status == "not_requested"


def test_a_homo_oligomers_copies_repeat_the_first_chains_alignment(sent):
    """ColabDesign tiles one alignment across identical chains, so both copies get chain 0's rows."""
    rows = [_A, *homolog_rows(_A, "C", 3)]
    _fold(
        AlphaFold2Config(backend="colabfold"),
        ComplexMSAs(per_chain={0: MSA(aligned_sequences=rows)}),
        chains=(_A, _A),
    )
    (call,) = sent
    assert _rows(call["a3m"][0]) == _rows(call["a3m"][1]) == rows


def test_paired_rows_go_to_paired_a3m_beside_the_unpaired_depth(sent):
    """--paired-a3m carries the row-aligned block; the depth rows stay in --a3m under each query."""
    paired_a, paired_b = [_A, *homolog_rows(_A, "C", 3)], [_B, *homolog_rows(_B, "C", 3)]
    deep_a = [_A, *homolog_rows(_A, "P", 5)]
    msas = ComplexMSAs(
        per_chain={0: MSA(aligned_sequences=paired_a), 1: MSA(aligned_sequences=paired_b)},
        unpaired_per_chain={0: MSA(aligned_sequences=deep_a)},
        paired=True,
    )
    _fold(AlphaFold2Config(backend="colabfold"), msas)
    (call,) = sent
    assert len(call["paired_a3m"]) == len(call["a3m"]) == 2
    assert [_rows(text) for text in call["paired_a3m"]] == [paired_a, paired_b]
    assert _rows(call["a3m"][0]) == [_A, *deep_a[1:]]


def test_a_single_sequence_fold_still_sends_a_query_file(sent):
    """use_msa=False means no homologs, not no file: the count rule is on chains, not on alignments."""
    _fold(AlphaFold2Config(backend="colabfold", use_msa=False), None)
    (call,) = sent
    assert [_rows(text) for text in call["a3m"]] == [[_A], [_B]]
    assert call["paired_a3m"] == []


# ── The flags the worker sends ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("num_chains", "active_models", "models"),
    [
        (1, [1], ["model_1_ptm"]),
        (2, [1], ["model_1_multimer_v3"]),
        (2, [3, 1, 5], ["model_3_multimer_v3", "model_1_multimer_v3", "model_5_multimer_v3"]),
    ],
)
def test_worker_folds_each_parameter_set_in_order_with_every_setting(monkeypatch, num_chains, active_models, models):
    """cf-af2 folds the one set --model names, so a set costs a fold; the family follows the chain count."""
    worker, folds = load_colabfold_worker(monkeypatch, "alphafold2")
    worker.dispatch(
        {
            "job": {},
            "device": "mps:0",
            "seed": 7,
            "num_recycles": 2,
            "active_models": active_models,
            "num_chains": num_chains,
            "a3m": ["a"] * num_chains,
            "paired_a3m": [],
        }
    )
    assert [call["model"] for call in folds] == models
    for call in folds:
        assert call["flags"] == ["--recycles=2", "--seed=7", "--max-msa=512", "--max-extra=1024", "--msa-mask=0.15"]
        assert (call["binary"], call["device"], call["suffix"]) == ("cf-af2", "mps:0", ".pdb")
        assert call["input_files"] == {"a3m": ["a"] * num_chains, "paired-a3m": []}


# ── Which fold is kept ──────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("chains", "best_summary", "worse_summary"),
    [
        # A monomer ranks on pLDDT alone, so the weaker pTM still wins.
        ((_A,), _summary(mean_plddt=90.0, ptm=0.1, iptm=None), _summary(mean_plddt=50.0, ptm=0.9, iptm=None)),
        # A complex ranks on 0.8*ipTM + 0.2*pTM, so the weaker pLDDT still wins.
        ((_A, _B), _summary(mean_plddt=50.0, iptm=0.9), _summary(mean_plddt=90.0, iptm=0.1)),
    ],
)
def test_the_best_ranked_parameter_sets_fold_is_kept(monkeypatch, chains, best_summary, worse_summary):
    """Every listed set is folded and one is returned, ranked as ColabFold ranks its own five."""
    chain_ids = ["A", "B"][: len(chains)]
    best = biopython_pdb(synthetic_cif(chain_ids))
    worse = biopython_pdb(synthetic_cif(["C", "D"][: len(chains)]))

    def fake_dispatch(toolkit, input_data, **kwargs):
        return {
            "samples": [
                {"structure": worse, "confidences": _CONFIDENCES, "summary": worse_summary},
                {"structure": best, "confidences": _CONFIDENCES, "summary": best_summary},
            ]
        }

    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.alphafold2.alphafold2.ToolInstance.dispatch", fake_dispatch
    )
    structure = _fold(AlphaFold2Config(backend="colabfold", use_msa=False, active_models=[1, 2]), chains=chains)
    assert structure.metrics["avg_plddt"] == pytest.approx(best_summary["mean_plddt"] / 100.0)
    assert structure.get_chain_ids() == chain_ids, "the fold kept must cover every chain of the complex"


def test_ranking_falls_back_to_plddt_when_a_complex_reports_no_iptm():
    """cf-af2 writes no ipTM for a single-chain fold, and a complex that reports none cannot be ranked by it."""
    assert ranking_score(0.9, 0.1, None, num_chains=2) == pytest.approx(0.9)


# ── The metrics ─────────────────────────────────────────────────────────────


def test_metrics_are_alphafold2s(sent):
    """Both ports write mean_plddt on AlphaFold 3's 0-100 scale; this toolkit reports 0-1."""
    metrics = _fold(AlphaFold2Config(backend="colabfold", use_msa=False)).metrics
    assert (metrics["avg_plddt"], metrics["ptm"], metrics["iptm"]) == (0.8, 0.7, 0.6)
    assert metrics["avg_pae"] == pytest.approx(2.0)
    assert metrics.get("pae") is None


def test_pae_matrix_on_request(sent):
    assert (
        _fold(AlphaFold2Config(backend="colabfold", use_msa=False, include_pae_matrix=True)).metrics["pae"]
        == (_CONFIDENCES["pae"])
    )


# ── A real fold ─────────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_real_fold_on_colabfold():
    """One fold on this machine's colabfold build (cuda on Linux, mps on a Mac)."""
    config = AlphaFold2Config.minimal(backend="colabfold", device="gpu", use_msa=False, seed=1)
    result = run_alphafold2(AlphaFold2Input(complexes=[[_A, _B]]), config)
    assert result.success, result.errors
    (structure,) = result.structures
    assert is_valid_structure(structure.structure)
    assert 0.0 < structure.metrics["avg_plddt"] <= 1.0
    assert structure.metrics["iptm"] is not None


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_every_active_parameter_set_is_folded_for_real():
    """Both sets fold and the better one comes back, whichever order they are asked for.

    A truncated fold keeps only the first set named, and that fold ranks at least as well as itself,
    so comparing two sets against one cannot catch it. Both orders can: only a backend that folds
    every set and ranks them returns the same structure either way.
    """

    def fold(active_models):
        config = AlphaFold2Config.minimal(
            backend="colabfold", device="gpu", use_msa=False, seed=1, active_models=active_models
        )
        result = run_alphafold2(AlphaFold2Input(complexes=[[_A]]), config)
        assert result.success, result.errors
        return result.structures[0]

    one, two = fold([1]), fold([2])
    assert one.metrics["avg_plddt"] != two.metrics["avg_plddt"], "the sets scored alike, so no order tells them apart"
    best = max((one, two), key=lambda structure: structure.metrics["avg_plddt"])
    for order in ([1, 2], [2, 1]):
        assert fold(order).structure == best.structure, f"active_models={order} did not return the better-ranked fold"


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_colabfold_writes_nothing_to_home(tmp_path, monkeypatch):
    """A fold keeps every file in the toolkit's weights folder; cf-af2's own defaults are under ``$HOME``."""
    from proto_tools.utils.proto_home import get_proto_home
    from proto_tools.utils.tool_instance import ToolInstance

    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("PROTO_HOME", str(get_proto_home()))
    monkeypatch.setenv("HOME", str(home))
    config = AlphaFold2Config.minimal(backend="colabfold", device="gpu", use_msa=False, seed=1)
    with ToolInstance.persist_tool("alphafold2", backend="colabfold", instance_name="colabfold_home_check"):
        result = run_alphafold2(AlphaFold2Input(complexes=[[_A]]), config, instance="colabfold_home_check")
    assert result.success, result.errors
    assert sorted(path.relative_to(home).as_posix() for path in home.rglob("*")) == []


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("colabfold")
def test_a_per_fold_flag_does_not_restart_the_colabfold_worker(caplog):
    """``num_recycles`` is passed per fold, so changing it keeps the worker and its loaded weights."""
    import logging

    from proto_tools.utils.tool_instance import ToolInstance

    inputs = AlphaFold2Input(complexes=[[_A]])
    base = {"backend": "colabfold", "device": "gpu", "use_msa": False, "seed": 42}
    with ToolInstance.persist_tool("alphafold2", backend="colabfold", instance_name="colabfold_reload_check"):
        first = run_alphafold2(inputs, AlphaFold2Config(**base, num_recycles=1), instance="colabfold_reload_check")
        with caplog.at_level(logging.INFO, logger="proto_tools.utils.tool_instance"):
            second = run_alphafold2(inputs, AlphaFold2Config(**base, num_recycles=2), instance="colabfold_reload_check")
    assert first.success and second.success, (first.errors, second.errors)
    # num_recycles rides on the job, not on the server signature, so nothing restarts for it.
    assert "restarting worker" not in caplog.text.lower()
    assert first.structures[0].structure != second.structures[0].structure
