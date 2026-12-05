"""Tests for the DREAM 2022 LegNet yeast promoter expression tool."""

import csv
import json
import logging
import math
from pathlib import Path

import pytest

from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE = Path(__file__).parents[2] / "proto_tools/tools/sequence_scoring/dream_models/standalone"


def _load_dream_worker(monkeypatch):
    """Import the standalone worker from its real path; it only imports torch when it loads models."""
    import importlib.util

    monkeypatch.syspath_prepend(str(Path(__file__).parents[2] / "proto_tools/utils/standalone_helpers_source"))
    spec = importlib.util.spec_from_file_location("_dream_models_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


# ── Validation ────────────────────────────────────────────────────────────────


def test_dream_legnet_yeast_input_normalizes_and_validates_sequences() -> None:
    """A single lowercase sequence becomes one uppercase item; only A, C, G, T and N are accepted."""
    from proto_tools.tools.sequence_scoring.dream_models import DreamLegNetYeastInput

    assert DreamLegNetYeastInput(sequences="acgtn" * 16).sequences == ["ACGTN" * 16]
    with pytest.raises(ValueError, match="Invalid nucleotide characters in sequence: U"):
        DreamLegNetYeastInput(sequences="U" * 80)


def test_dream_legnet_yeast_config_checkpoint() -> None:
    """The bundled model runs anywhere, a local file only locally; an empty checkpoint is rejected."""
    from proto_tools.tools.sequence_scoring.dream_models import DreamLegNetYeastConfig

    assert DreamLegNetYeastConfig().remote_unsupported_reason("modal") is None
    reason = DreamLegNetYeastConfig(model_checkpoint="/data/legnet.pth").remote_unsupported_reason("modal")
    assert reason is not None and "local file" in reason
    with pytest.raises(ValueError, match="model_checkpoint must not be empty"):
        DreamLegNetYeastConfig(model_checkpoint="")


def test_dream_legnet_yeast_bundle_and_flanks_match_worker_and_setup(monkeypatch) -> None:
    """Bundled name, adapters and plasmid window agree between tool, worker and setup.sh."""
    from proto_tools.tools.sequence_scoring.dream_models import (
        DREAM_LEGNET_BUNDLED,
        DREAM_YEAST_3P_ADAPTER,
        DREAM_YEAST_5P_ADAPTER,
    )

    worker = _load_dream_worker(monkeypatch)
    assert set(worker._LEGNET_BUNDLED) == {DREAM_LEGNET_BUNDLED}
    assert (worker.YEAST_5P_ADAPTER, worker.YEAST_3P_ADAPTER) == (DREAM_YEAST_5P_ADAPTER, DREAM_YEAST_3P_ADAPTER)
    setup = (_STANDALONE / "setup.sh").read_text()
    assert f'"${{WEIGHTS_DIR}}/{worker._LEGNET_BUNDLED[DREAM_LEGNET_BUNDLED]}"' in setup
    # Upstream drops the 5' adapter from the data-file format and prepends plasmid sequence that ends with it.
    assert len(worker.YEAST_PLASMID_5P) == worker.LEGNET_SEQSIZE
    assert worker.YEAST_PLASMID_5P.endswith(DREAM_YEAST_5P_ADAPTER)
    region = "ACGT" * 20
    window = worker.legnet_window(region)
    assert len(window) == 150 and window.endswith(region + DREAM_YEAST_3P_ADAPTER)
    assert worker.reverse_complement("AACGTN") == "NACGTT"


def test_dream_legnet_yeast_run_dispatches_and_maps_scores(monkeypatch, tmp_path, caplog) -> None:
    """The run function strips or keeps flanks, warns off 80 bp, rejects long regions, and exports."""
    import proto_tools.tools.sequence_scoring.dream_models.dream_legnet_yeast as legnet_yeast
    from proto_tools.tools.sequence_scoring.dream_models import (
        DREAM_YEAST_3P_ADAPTER,
        DREAM_YEAST_5P_ADAPTER,
        DreamLegNetYeastConfig,
        DreamLegNetYeastInput,
        run_dream_legnet_yeast,
    )

    payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        return {"expression": [float(i) + 0.5 for i in range(len(payload["regions"]))]}

    monkeypatch.setattr(legnet_yeast.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    tagged = DREAM_YEAST_5P_ADAPTER + "A" * 80 + DREAM_YEAST_3P_ADAPTER
    tagged_c = DREAM_YEAST_5P_ADAPTER + "C" * 80 + DREAM_YEAST_3P_ADAPTER
    result = run_dream_legnet_yeast(
        DreamLegNetYeastInput(sequences=[tagged, tagged_c.lower()]),
        DreamLegNetYeastConfig(add_flanks=False, device="cpu"),
    )
    toolkit, payload = payloads[-1]
    assert (toolkit, payload["operation"], payload["regions"]) == ("dream_models", "legnet_yeast", ["A" * 80, "C" * 80])
    assert [r.scores["expression"] for r in result.results] == [0.5, 1.5]
    assert result.results[0].sequence == tagged
    assert_metrics_in_spec(result)

    with caplog.at_level(logging.WARNING, logger=legnet_yeast.__name__):
        run_dream_legnet_yeast(DreamLegNetYeastInput(sequences=["C" * 70]), DreamLegNetYeastConfig(device="cpu"))
    assert "trained on 80 bp" in caplog.text
    assert payloads[-1][1]["regions"] == ["C" * 70]

    with pytest.raises(ValueError, match="1-137 bp"):
        run_dream_legnet_yeast(DreamLegNetYeastInput(sequences=["C" * 138]), DreamLegNetYeastConfig(device="cpu"))
    with pytest.raises(ValueError, match="must start with the DREAM 5' adapter"):
        run_dream_legnet_yeast(
            DreamLegNetYeastInput(sequences=["A" * 110]), DreamLegNetYeastConfig(add_flanks=False, device="cpu")
        )

    result.export(name="legnet", export_path=str(tmp_path), file_format="csv")
    rows = list(csv.DictReader((tmp_path / "legnet.csv").open()))
    assert [(row["sequence_index"], row["expression"]) for row in rows] == [("0", "0.5"), ("1", "1.5")]
    result.export(name="legnet", export_path=str(tmp_path), file_format="json")
    assert json.loads((tmp_path / "legnet.json").read_text())["results"][1]["scores"]["expression"] == 1.5


# ---------------------------------------------------------------------------
# Integration tests

# Random regions of five DREAM 2022 test sequences (filtered_test_data_with_MAUDE_expression.txt rows 0, 115,
# 218, 1785 and 586: a random sequence, native promoter YDL047W.5, challenging GA.Glu.EDV.vs.CD.pareto_386_38,
# high-expression GA.EDV.Glu.high_140, low-expression GA.EDV.Glu.low_434), then the first with N at region
# positions 11, 41 and 42, and the last 70 bp of the challenging one. Expected values are upstream
# autosome-ru/LegNet legnet/test.py (commit a2cdc76, DREAM 2022 test.sh arguments, CPU float32) on the same
# sequences in adapter-region-adapter format; see llm_biology_evals analyses/dream_models_reference.
_REFERENCE_REGIONS: list[str] = [
    "AAAAAAAAAAAAAAAAAAAAAAACTAGCAAACCAATGAAGCGGCTTGGCTTACAGGTACATTTTACCTTAGCGCTAAATG",
    "AAAAAAAAAAAGAAAAAGAAAGAAAAAGGGGGAATAACACAGCCGCGGGTAACATGAAGCGGCGCGAGCGATACTTCCGT",
    "AAAAAAATGTCTGGATGTTAGAACATCTAGGTAAGATAACTACAATAGTTAATGGACGGGTAAGGAGGCTCCGTCGCCAT",
    "AAATTGTCCGGGTAATTTGAGTGTTTCAGGTTGGGGCCCCTCTCGTAGGTAGTGACCCTCCCCGTCCACCTTTGTCGAGT",
    "AAAAGGCTATTTGATATGTTAAAAGAAGGATGCCAAGACCTATATGGTACTTAGGGGGGGATATTGCTTGTGGGACCCTT",
    "AAAAAAAAAANAAAAAAAAAAAACTAGCAAACCAATGAAGNNGCTTGGCTTACAGGTACATTTTACCTTAGCGCTAAATG",
    "CTGGATGTTAGAACATCTAGGTAAGATAACTACAATAGTTAATGGACGGGTAAGGAGGCTCCGTCGCCAT",
]
_REFERENCE_EXPRESSION: list[float] = [12.940731, 14.985948, 10.757820, 16.377439, 6.584408, 11.214013, 9.101468]


@pytest.mark.uses_env
def test_dream_legnet_yeast_matches_upstream_legnet() -> None:
    """The default config reproduces upstream LegNet test.py on DREAM test regions, N bases and a 70 bp region."""
    from proto_tools.tools.sequence_scoring.dream_models import (
        DreamLegNetYeastConfig,
        DreamLegNetYeastInput,
        run_dream_legnet_yeast,
    )

    result = run_dream_legnet_yeast(
        DreamLegNetYeastInput(sequences=_REFERENCE_REGIONS), DreamLegNetYeastConfig(device="cpu")
    )
    assert result.success, result.errors
    assert result.tool_id == "dream-legnet-yeast"
    assert [r.scores["expression"] for r in result.results] == pytest.approx(_REFERENCE_EXPRESSION, abs=1e-4)
    assert_metrics_in_spec(result)


@pytest.mark.benchmark("dream-legnet-yeast")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_dream_legnet_yeast_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark dream-legnet-yeast on 5000 random 80 bp regions (cold + warm)."""
    from proto_tools.tools.sequence_scoring.dream_models import (
        DreamLegNetYeastConfig,
        DreamLegNetYeastInput,
        run_dream_legnet_yeast,
    )

    inputs = DreamLegNetYeastInput(sequences=random_dna_sequences(n=5000, length=80, seed=0))
    config = DreamLegNetYeastConfig()

    result = benchmark_twice(request, "dream_models", lambda: run_dream_legnet_yeast(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "dream-legnet-yeast"
    assert len(result.results) == 5000
    assert all(math.isfinite(r.scores["expression"]) for r in result.results)
