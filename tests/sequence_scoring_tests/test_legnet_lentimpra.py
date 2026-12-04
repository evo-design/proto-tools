"""Tests for the MPRA-LegNet lentiMPRA activity scoring tool."""

import csv
import json
import logging
import math
from pathlib import Path

import pytest

from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).parents[2] / "proto_tools/tools/sequence_scoring/legnet_lentimpra/standalone"


def _load_legnet_worker(monkeypatch):
    """Import the standalone worker from its real path; it only imports torch when it loads models."""
    import importlib.util

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "proto_tools/utils/standalone_helpers_source"))
    spec = importlib.util.spec_from_file_location("_legnet_lentimpra_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


# ── Validation ────────────────────────────────────────────────────────────────


def test_legnet_lentimpra_input_normalizes_and_validates_sequences() -> None:
    """A single lowercase sequence becomes one uppercase item; only A, C, G, T and N are accepted."""
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import LegNetLentiMPRAScoreInput

    assert LegNetLentiMPRAScoreInput(sequences="acgtn" * 40).sequences == ["ACGTN" * 40]
    with pytest.raises(ValueError, match="Invalid nucleotide characters in sequence: U"):
        LegNetLentiMPRAScoreInput(sequences="U" * 200)


def test_legnet_lentimpra_config_checkpoint_and_cell_types() -> None:
    """The bundled release runs anywhere, a local directory only locally; cell types are de-duplicated."""
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import LegNetLentiMPRAScoreConfig

    assert LegNetLentiMPRAScoreConfig().remote_unsupported_reason("modal") is None
    reason = LegNetLentiMPRAScoreConfig(model_checkpoint="/data/my_legnet").remote_unsupported_reason("modal")
    assert reason is not None and "local directory" in reason
    with pytest.raises(ValueError, match="model_checkpoint must not be empty"):
        LegNetLentiMPRAScoreConfig(model_checkpoint="")
    assert LegNetLentiMPRAScoreConfig(cell_types=["K562", "HepG2", "K562"]).cell_types == ["K562", "HepG2"]


def test_legnet_lentimpra_bundle_and_adapters_match_worker_and_setup(monkeypatch) -> None:
    """The bundled name, cell types and adapters agree between tool, worker and setup.sh."""
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import (
        LEGNET_LENTIMPRA_3P_ADAPTER,
        LEGNET_LENTIMPRA_5P_ADAPTER,
        LEGNET_LENTIMPRA_BUNDLED,
        LEGNET_LENTIMPRA_CELL_TYPES,
    )

    worker = _load_legnet_worker(monkeypatch)
    assert set(worker._BUNDLED_CHECKPOINTS) == {LEGNET_LENTIMPRA_BUNDLED}
    assert worker.CELL_TYPES == LEGNET_LENTIMPRA_CELL_TYPES
    assert (worker.ADAPTER_5P, worker.ADAPTER_3P) == (LEGNET_LENTIMPRA_5P_ADAPTER, LEGNET_LENTIMPRA_3P_ADAPTER)
    setup = (_STANDALONE / "setup.sh").read_text()
    assert f'LEGNET_MODELS_DIR="${{WEIGHTS_DIR}}/{worker._BUNDLED_CHECKPOINTS[LEGNET_LENTIMPRA_BUNDLED]}"' in setup
    assert "(HepG2|K562|WTC11)" in setup


def test_legnet_lentimpra_worker_helpers(monkeypatch, tmp_path) -> None:
    """Reverse complement keeps N; checkpoint files are parsed into (test fold, validation fold)."""
    worker = _load_legnet_worker(monkeypatch)
    assert worker.reverse_complement("AACGTN") == "NACGTT"
    for name in ("best_model_test10_val2.ckpt", "best_model_test1_val3.ckpt", "config.json", "notes.txt"):
        (tmp_path / name).write_text("")
    assert [(t, v) for t, v, _ in worker.fold_checkpoints(tmp_path)] == [(1, 3), (10, 2)]
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="no best_model_test"):
        worker.fold_checkpoints(empty)


def test_legnet_lentimpra_run_dispatches_and_maps_scores(monkeypatch, tmp_path, caplog) -> None:
    """The run function sends the config, maps one score per cell, warns off 230 bp, and exports."""
    import proto_tools.tools.sequence_scoring.legnet_lentimpra.legnet_lentimpra_score as legnet_score
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import (
        LegNetLentiMPRAScoreConfig,
        LegNetLentiMPRAScoreInput,
        run_legnet_lentimpra_score,
    )

    payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {"activity": {"WTC11": [0.5, -1.0], "HepG2": [1.25, 0.0]}, "num_models": 9}

    monkeypatch.setattr(legnet_score.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    config = LegNetLentiMPRAScoreConfig(cell_types=["WTC11", "HepG2"], test_fold=3, device="cpu")
    with caplog.at_level(logging.WARNING, logger=legnet_score.__name__):
        result = run_legnet_lentimpra_score(LegNetLentiMPRAScoreInput(sequences=["A" * 200, "C" * 180]), config)
    assert "trained on 230 bp" in caplog.text

    toolkit, payload = payloads[0]
    assert toolkit == "legnet_lentimpra"
    assert (payload["cell_types"], payload["test_fold"], payload["add_adapters"]) == (["WTC11", "HepG2"], 3, True)
    assert [dict(r.scores.items()) for r in result.results] == [
        {"WTC11": 0.5, "HepG2": 1.25},
        {"WTC11": -1.0, "HepG2": 0.0},
    ]
    assert (result.num_models, result.test_fold) == (9, 3)
    assert_metrics_in_spec(result)

    result.export(name="legnet", export_path=str(tmp_path), file_format="csv")
    rows = list(csv.DictReader((tmp_path / "legnet.csv").open()))
    assert [(row["sequence_index"], row["WTC11"], row["HepG2"]) for row in rows] == [
        ("0", "0.5", "1.25"),
        ("1", "-1.0", "0.0"),
    ]
    result.export(name="legnet", export_path=str(tmp_path), file_format="json")
    assert json.loads((tmp_path / "legnet.json").read_text())["results"][1]["scores"]["HepG2"] == 0.0

    with pytest.raises(ValueError, match="at least 16 bp"):
        run_legnet_lentimpra_score(
            LegNetLentiMPRAScoreInput(sequences=["ACGT"]),
            LegNetLentiMPRAScoreConfig(add_adapters=False, device="cpu"),
        )


# ---------------------------------------------------------------------------
# Integration tests

# 200 bp elements (adapters removed) from cross-validation fold 1 of the Agarwal et al. 2025 libraries
# (human_legnet datasets/original), forward orientation: HepG2 DNasePeakNoPromoter10096, K562
# peak10005, WTC11 seq10129_F, and peak10005 with three bases set to N. Expected values are upstream
# human_legnet's own inference (FastaDataset + LitModel + Lightning predict, forward/reverse average as
# in fasta_predict.py) on CPU in float32, averaged over all 90 checkpoints or over the 9 that held out
# fold 1; see llm_biology_evals analyses/legnet_lentimpra_reference.
_REFERENCE_ELEMENTS: list[str] = [
    # HepG2 DNasePeakNoPromoter10096
    (
        "CAACAGTCTGATGACTAGCAGCAAAAAGACATGTAGCTGAAATGCCAGTGCACATAGCTAATGTAAACAAGTTGAGGGGAGCAACGGAAACAGTGCTGTA"
        "AACTGGAAACATGCCACGTGAGTCATGCTGGAAGGATGTGAGGGTGTTGAGTCTGTAGAAAGCAAACAGACTTTGAGACGACTGGGCAGGAATCAGGGTT"
    ),
    # K562 peak10005
    (
        "TCCCTGGTGGTCTAGTGGTTAGGATTCGGCGCTCTCACCGCCGCGGCCCGGGTTCGATTCCCGGTCAGGAAAGTAAGCCGTTTTAAAAACTGTTGCCGCA"
        "GGGCTAACCATAGGTGATGTTCCCAGAGTCAGCTATGACTTGACTTCTAAACAAAGGGCAAAACGCACCTGGTGTCCTCATTTTGCAGAGTAGTTACCTG"
    ),
    # WTC11 seq10129_F
    (
        "CATTGCTGATGCTTGAGTAGGCAGTTCTATGCTCAAAGTGTAAACAAAGGGCAGGGGAGCTCAAACTGAGTGGAGCCCCCCACAGCTCAGCAAGGCCTAC"
        "TGCCTCTCTAGATTCCACCTCTAGGGGCAGGGCGTATCTGAACAAAAGACAGCAGACAGCTTCTCCAGACTTAAAAGTCCCTGCCTAACAGCTCTGAAGA"
    ),
    # K562 peak10005 with N at element positions 51, 106 and 107
    (
        "TCCCTGGTGGTCTAGTGGTTAGGATTCGGCGCTCTCACCGCCGCGGCCCGNGTTCGATTCCCGGTCAGGAAAGTAAGCCGTTTTAAAAACTGTTGCCGCA"
        "GGGCTNNCCATAGGTGATGTTCCCAGAGTCAGCTATGACTTGACTTCTAAACAAAGGGCAAAACGCACCTGGTGTCCTCATTTTGCAGAGTAGTTACCTG"
    ),
]
_REFERENCE_ALL: dict[str, list[float]] = {
    "HepG2": [1.253579, -0.951540, -0.179391, -0.887028],
    "K562": [-0.144705, -0.497031, 0.027126, -0.466027],
    "WTC11": [-1.090175, -0.734204, -0.583496, -0.767337],
}
_REFERENCE_FOLD1: dict[str, list[float]] = {
    "HepG2": [0.921762, -0.946146, -0.145132, -0.878632],
    "K562": [-0.123608, -0.498705, 0.006159, -0.469045],
    "WTC11": [-1.111423, -0.917002, -0.580710, -0.919883],
}


@pytest.mark.uses_env
def test_legnet_lentimpra_matches_upstream_human_legnet() -> None:
    """The default config (all 90 models per cell type) and test_fold=1 reproduce upstream's predictions."""
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import (
        LegNetLentiMPRAScoreConfig,
        LegNetLentiMPRAScoreInput,
        run_legnet_lentimpra_score,
    )

    inputs = LegNetLentiMPRAScoreInput(sequences=_REFERENCE_ELEMENTS)
    default = run_legnet_lentimpra_score(inputs, LegNetLentiMPRAScoreConfig(device="cpu"))
    assert default.success, default.errors
    assert default.tool_id == "legnet_lentimpra-score"
    assert default.num_models == 90
    for cell, expected in _REFERENCE_ALL.items():
        assert [r.scores[cell] for r in default.results] == pytest.approx(expected, abs=1e-5)
    assert_metrics_in_spec(default)

    held_out = run_legnet_lentimpra_score(inputs, LegNetLentiMPRAScoreConfig(device="cpu", test_fold=1))
    assert held_out.success, held_out.errors
    assert held_out.num_models == 9
    for cell, expected in _REFERENCE_FOLD1.items():
        assert [r.scores[cell] for r in held_out.results] == pytest.approx(expected, abs=1e-5)


@pytest.mark.uses_env
def test_legnet_lentimpra_reproduces_published_held_out_prediction() -> None:
    """Fold-1 models on both orientations reproduce the published held-out score of an element.

    Zenodo 10558183's ``scores/final/HepG2/.../testfold_1.tsv`` lists DNasePeakNoPromoter10096 at
    1.3376778: twice the mean over both orientations of the nine fold-1 models' strand-averaged
    predictions, computed upstream under 16-bit mixed precision.
    """
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import (
        LegNetLentiMPRAScoreConfig,
        LegNetLentiMPRAScoreInput,
        run_legnet_lentimpra_score,
    )

    forward = _REFERENCE_ELEMENTS[0]
    reverse = "".join({"A": "T", "C": "G", "G": "C", "T": "A"}[b] for b in reversed(forward))
    result = run_legnet_lentimpra_score(
        LegNetLentiMPRAScoreInput(sequences=[forward, reverse]),
        LegNetLentiMPRAScoreConfig(device="cpu", cell_types=["HepG2"], test_fold=1),
    )
    assert result.success, result.errors
    published = 1.3376777777777775
    assert sum(r.scores["HepG2"] for r in result.results) == pytest.approx(published, abs=2e-3)


@pytest.mark.benchmark("legnet_lentimpra-score")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_legnet_lentimpra_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark legnet_lentimpra-score on 5000 elements of 200 bp, all 270 models (cold + warm)."""
    from proto_tools.tools.sequence_scoring.legnet_lentimpra import (
        LegNetLentiMPRAScoreConfig,
        LegNetLentiMPRAScoreInput,
        run_legnet_lentimpra_score,
    )

    inputs = LegNetLentiMPRAScoreInput(sequences=random_dna_sequences(n=5000, length=200, seed=0))
    config = LegNetLentiMPRAScoreConfig()

    result = benchmark_twice(request, "legnet_lentimpra", lambda: run_legnet_lentimpra_score(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "legnet_lentimpra-score"
    assert len(result.results) == 5000
    assert all(math.isfinite(r.scores[cell]) for r in result.results for cell in result.cell_types)
