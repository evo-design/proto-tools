"""Tests for the DeepSTABp melting temperature tool."""

import csv
import importlib.util
import re
import sys
from pathlib import Path

import pytest

from proto_tools.tools import (
    DeepSTABpPredictConfig,
    DeepSTABpPredictInput,
    run_deepstabp_predict,
)
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_STANDALONE_DIR = (
    Path(__file__).resolve().parents[2] / "proto_tools" / "tools" / "protein_property" / "deepstabp" / "standalone"
)

# The DeepSTABp web server's example (Arabidopsis CYSTM3) and E. coli thioredoxin.
_CYSTM3 = "MAQYHQQHEMKQTMAETQYVTAPPPMGYPVMMKDSPQTVQPPHEGQSKGSGGFLRGCLAAMCCCCVLDCVF"
_TRX = "SDKIIHLTDDSFDTDVLKADGAILVDFWAEWCGPCKMIAPILDEIADEYQGKLTVAKLNIDQNPGTAPKYGIRGIPTLLLFKNGEVAASKVGALSKGQLKEFLDANLA"


@pytest.fixture
def standalone_module(monkeypatch):
    """Load the standalone ``inference.py`` with the shared helpers real workers use."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_deepstabp_si_for_tests", _STANDALONE_DIR / "inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ── Validation ────────────────────────────────────────────────────────────────


def test_deepstabp_input_normalizes_single_lowercase_sequence():
    """A single lowercase string becomes a one-element upper-case list."""
    inputs = DeepSTABpPredictInput(sequences="mkt")
    assert inputs.sequences == ["MKT"]


def test_deepstabp_input_accepts_ambiguity_codes():
    """X, B, Z, U, O and J pass validation (the worker reads them as X)."""
    inputs = DeepSTABpPredictInput(sequences=["MKXBZUOJ"])
    assert inputs.sequences == ["MKXBZUOJ"]


def test_deepstabp_input_rejects_invalid_characters():
    """Digits and gap characters are rejected with their position."""
    with pytest.raises(ValueError, match=r"invalid character\(s\) \['-'\] starting at position 3"):
        DeepSTABpPredictInput(sequences=["MK-T"])


def test_deepstabp_input_rejects_empty_sequence():
    """An empty sequence has nothing to embed."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: cannot be empty"):
        DeepSTABpPredictInput(sequences=["MKT", ""])


def test_deepstabp_config_remote_rejects_local_checkpoint(tmp_path):
    """A custom checkpoint path cannot reach a remote worker; the bundled name can."""
    assert DeepSTABpPredictConfig().remote_unsupported_reason("modal") is None
    custom = str(tmp_path / "custom.ckpt")
    reason = DeepSTABpPredictConfig(model_checkpoint=custom).remote_unsupported_reason("modal")
    assert reason is not None and "local file" in reason


# ── Worker ────────────────────────────────────────────────────────────────────


def test_deepstabp_setup_downloads_every_bundled_checkpoint(standalone_module):
    """setup.sh fetches each bundled checkpoint file the worker resolves names to."""
    setup = (_STANDALONE_DIR / "setup.sh").read_text()
    for filename in standalone_module._BUNDLED_CHECKPOINTS.values():
        assert re.search(rf"\$\{{WEIGHTS_DIR\}}/{re.escape(filename)}", setup), filename


def test_deepstabp_worker_rejects_missing_custom_checkpoint(standalone_module, tmp_path):
    """An unknown name that is not a file fails with a clear error instead of loading anything."""
    with pytest.raises(FileNotFoundError, match="neither a bundled name"):
        standalone_module._resolve_checkpoint(str(tmp_path / "missing.ckpt"))


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
def test_deepstabp_predict_basic_execution():
    """Two proteins get finite Tm predictions in the training range, in input order."""
    result = run_deepstabp_predict(DeepSTABpPredictInput(sequences=[_CYSTM3, _TRX]), DeepSTABpPredictConfig())
    assert result.success
    assert result.tool_id == "deepstabp-predict"
    assert len(result.results) == 2
    for metrics in result.results:
        assert_metrics_in_spec(metrics)
        assert 20.0 < metrics["melting_temperature"] < 110.0
    assert result.results[0]["melting_temperature"] != result.results[1]["melting_temperature"]


@pytest.mark.uses_gpu
def test_deepstabp_predict_conditions_change_prediction():
    """Measurement condition and growth temperature both feed the regressor."""
    inputs = DeepSTABpPredictInput(sequences=[_TRX])
    lysate = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(measurement_condition="lysate"))
    cell = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(measurement_condition="cell"))
    hot = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(growth_temperature=70))
    base = lysate.results[0]["melting_temperature"]
    assert cell.results[0]["melting_temperature"] != pytest.approx(base, abs=1e-3)
    assert hot.results[0]["melting_temperature"] != pytest.approx(base, abs=1e-3)


@pytest.mark.uses_gpu
def test_deepstabp_predict_batching_matches_single(tmp_path):
    """Padded batches agree with one-at-a-time embedding to within float noise, and export to CSV."""
    inputs = DeepSTABpPredictInput(sequences=[_CYSTM3, _TRX])
    single = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(batch_size=1))
    batched = run_deepstabp_predict(inputs, DeepSTABpPredictConfig(batch_size=2))
    for a, b in zip(single.results, batched.results, strict=True):
        assert a["melting_temperature"] == pytest.approx(b["melting_temperature"], abs=0.05)

    single.export("tm", export_path=tmp_path, file_format="csv")
    with (tmp_path / "tm.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    assert [row["index"] for row in rows] == ["0", "1"]
    assert float(rows[0]["melting_temperature"]) == pytest.approx(single.results[0]["melting_temperature"])


@pytest.mark.benchmark("deepstabp-predict")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_deepstabp_predict_benchmark(request):
    """Benchmark deepstabp-predict on 100 sequences of length 300 (cold + warm)."""
    inputs = DeepSTABpPredictInput(sequences=random_protein_sequences(n=100, length=300, seed=0))
    config = DeepSTABpPredictConfig(batch_size=8)

    result = benchmark_twice(request, "deepstabp", lambda: run_deepstabp_predict(inputs, config))
    validate_output(result)

    assert result.tool_id == "deepstabp-predict"
    assert len(result.results) == 100
    for metrics in result.results:
        assert_metrics_in_spec(metrics)
