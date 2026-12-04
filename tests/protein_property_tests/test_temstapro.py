"""Tests for the TemStaPro thermostability toolkit."""

import importlib
import json
import sys
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.tools import (
    TemStaProPredictConfig,
    TemStaProPredictInput,
    TemStaProPrediction,
    TemStaProPredictOutput,
    run_temstapro_predict,
)
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

# The standalone inference.py imports the worker-injected ``standalone_helpers`` package, which
# only sits on sys.path inside a tool venv. Its label logic is plain Python, so add the source dir
# and import it to test the ports of upstream's results.py without building the env.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_inference = importlib.import_module("proto_tools.tools.protein_property.temstapro.standalone.inference")

_RANGES_6 = ["<40", "[40-45)", "[45-50)", "[50-55)", "[55-60)", "[60-65)", "65<="]

# AaCas12b from upstream tests/data/multiple_sequences.fasta. Upstream's expected output
# (tests/outputs/temstapro_005.out, printed to 4 significant figures) gives the probabilities below.
_AACAS12B = (
    "MAVKSMKVKLRLDNMPEIRAGLWKLHTEVNAGVRYYTEWLSLLRQENLYRRSPNGDGEQECYKTAEECKAELLERLRARQVENGHCGPAGSDDELLQLAR"
    "QLYELLVPQAIGAKGDAQQIARKFLSPLADKDAVGGLGIAKAGNKPRWVRMREAGEPGWEEEKAKAEARKSTDRTADVLRALADFGLKPLMRVYTDSDMS"
    "SVQWKPLRKGQAVRTWDRDMFQQAIERMMSWESWNQRVGEAYAKLVEQKSRFEQKNFVGQEHLVQLVNQLQQDMKEASHGLESKEQTAHYLTGRALRGSD"
    "KVFEKWEKLDPDAPFDLYDTEIKNVQRRNTRRFGSHDLFAKLAEPKYQALWREDASFLTRYAVYNSIVRKLNHAKMFATFTLPDATAHPIWTRFDKLGGN"
    "LHQYTFLFNEFGEGRHAIRFQKLLTVEDGVAKEVDDVTVPISMSAQLDDLLPRDPHELVALYFQDYGAEQHLAGEFGGAKIQYRRDQLNHLHARRGARDV"
    "YLNLSVRVQSQSEARGERRPPYAAVFRLVGDNHRAFVHFDKLSDYLAEHPDDGKLGSEGLLSGLRVMSVDLGLRTSASISVFRVARKDELKPNSEGRVPF"
    "CFPIEGNENLVAVHERSQLLKLPGETESKDLRAIREERQRTLRQLRTQLAYLRLLVRCGSEDVGRRERSWAKLIEQPMDANQMTPDWREAFEDELQKLKS"
    "LYGICGDREWTEAVYESVRRVWRHMGKQVRDWRKDVRSGERPKIRGYQKDVVGGNSIEQIEYLERQYKFLKSWSFFGKVSGQVIRAEKGSRFAITLREHI"
    "DHAKEDRLKKLADRIIMEALGYVYALDDERGKGKWVAKYPPCQLILLEELSEYQFNNDRPPSENNQLMQWSHRGVFQELLNQAQVHDLLVGTMYAAFSSR"
    "FDARTGAPGIRCRRVPARCAREQNPEPFPWWLNKFVAEHKLDGCPLRADDLIPTGEGEFFVSPFSAEEGDFHQIHADLNAAQNLQRRLWSDFDISQIRLR"
    "CDWGEVDGEPVLIPRTTGKRTADSYGNKVFYTKTGVTYYERERGKKRRKVFAQEELSEEEAELLVEADEAREKSVVLMRDPSGIINRGDWTRQKEFWSMV"
    "NQRIEGYLVKQIRSRVRLQESACENTGDI"
)
_AACAS12B_UPSTREAM = {
    "prob_t40": 8.508e-01,
    "prob_t45": 8.293e-01,
    "prob_t50": 4.436e-01,
    "prob_t55": 3.482e-01,
    "prob_t60": 6.153e-02,
    "prob_t65": 1.086e-03,
}
# Upstream's expected output is rounded to 4 significant figures and was produced on other
# hardware, so agreement is checked to an absolute 5e-3.
_UPSTREAM_ATOL = 5e-3

# ── Input validation ──────────────────────────────────────────────────────────


def test_temstapro_input_normalizes_single_sequence():
    """A bare string becomes a one-element list."""
    assert TemStaProPredictInput(sequences="MKTAYIAK").sequences == ["MKTAYIAK"]


def test_temstapro_input_rejects_lowercase():
    """Lowercase residues are rejected with their position rather than silently uppercased."""
    with pytest.raises(ValueError, match=r"invalid character\(s\) \['k'\] starting at position 2"):
        TemStaProPredictInput(sequences=["MkTA"])


def test_temstapro_input_rejects_empty_sequence():
    """An empty sequence has no mean embedding."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: cannot be empty"):
        TemStaProPredictInput(sequences=["MKTA", ""])


def test_temstapro_input_accepts_rare_residues():
    """U, Z, O, B and X are in the ProtT5 vocabulary and are passed through."""
    assert TemStaProPredictInput(sequences=["MUZOBX"]).sequences == ["MUZOBX"]


# ── Upstream label logic (results.py ports) ───────────────────────────────────


@pytest.mark.parametrize(
    ("predictions", "left", "right"),
    [
        ([0.9, 0.8, 0.4, 0.3, 0.1, 0.0], "[45-50)", "[45-50)"),
        ([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], "<40", "<40"),
        ([0.9, 0.9, 0.9, 0.9, 0.9, 0.9], "65<=", "65<="),
        # Non-monotonic: the first negative is at 45 C, the last positive at 55 C.
        ([0.9, 0.2, 0.7, 0.6, 0.1, 0.1], "[40-45)", "[55-60)"),
    ],
)
def test_temstapro_temperature_labels(predictions, left, right):
    """Left-hand scans upward to the first negative; right-hand scans down to the last positive."""
    assert _inference.temperature_label(predictions, _RANGES_6, left_hand=True) == left
    assert _inference.temperature_label(predictions, _RANGES_6, left_hand=False) == right


def test_temstapro_clash_flags_rising_predictions():
    """A clash is a rounded prediction that rises with temperature."""
    assert _inference.detect_clash([0.9, 0.2, 0.7, 0.1, 0.1, 0.1])
    assert not _inference.detect_clash([0.9, 0.8, 0.4, 0.3, 0.1, 0.0])


def test_temstapro_thermophilicity_needs_agreeing_labels():
    """Thermophilicity is set from the label only when the two scans agree."""
    assert _inference.thermophilicity("[50-55)", "[50-55)") == "thermophilic"
    assert _inference.thermophilicity("80<=", "80<=") == "hyperthermophilic"
    assert _inference.thermophilicity("[40-45)", "[55-60)") == "undetermined"


# ── Export ────────────────────────────────────────────────────────────────────


def _fake_output() -> TemStaProPredictOutput:
    prediction = TemStaProPrediction(
        **{f"prob_t{t}": 0.5 for t in [40, 45, 50, 55, 60, 65]},
        left_hand_label="65<=",
        right_hand_label="65<=",
        clash=False,
    )
    return TemStaProPredictOutput(predictions=[prediction], thresholds=[40, 45, 50, 55, 60, 65])


def test_export_csv(tmp_path):
    """CSV has one probability column per threshold followed by the labels."""
    _fake_output().export(name="out", export_path=tmp_path, file_format="csv")
    header = (tmp_path / "out.csv").read_text().splitlines()[0].split(",")
    assert header == [f"prob_t{t}" for t in [40, 45, 50, 55, 60, 65]] + [
        "left_hand_label",
        "right_hand_label",
        "clash",
        "thermophilicity",
    ]


def test_export_json(tmp_path):
    """JSON carries the metrics and labels per sequence."""
    _fake_output().export(name="out", export_path=tmp_path, file_format="json")
    rows = json.loads((tmp_path / "out.json").read_text())
    assert rows[0]["prob_t65"] == 0.5
    assert rows[0]["left_hand_label"] == "65<="


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_gpu
def test_temstapro_predict_matches_upstream_expected_output():
    """AaCas12b reproduces upstream's committed expected probabilities and labels."""
    result = run_temstapro_predict(TemStaProPredictInput(sequences=[_AACAS12B]), TemStaProPredictConfig())
    assert result.success
    assert result.tool_id == "temstapro-predict"
    prediction = result.predictions[0]
    for metric, expected in _AACAS12B_UPSTREAM.items():
        assert prediction[metric] == pytest.approx(expected, abs=_UPSTREAM_ATOL), metric
    assert (prediction.left_hand_label, prediction.right_hand_label, prediction.clash) == ("[45-50)", "[45-50)", False)
    assert prediction.thermophilicity is None
    assert_metrics_in_spec(result)


@pytest.mark.uses_gpu
def test_temstapro_predict_more_thresholds_batch():
    """The extended range adds three thresholds and a thermophilicity label, index-aligned."""
    sequences = ["MTVKSIKVKLRLDNMPEIRAGLWKLHTEVNAGVRYYTEWLSLLRQEN", _AACAS12B, "MAVKSMKVKLRLDNMPEIR"]
    result = run_temstapro_predict(
        TemStaProPredictInput(sequences=sequences), TemStaProPredictConfig(more_thresholds=True)
    )
    assert result.thresholds == [40, 45, 50, 55, 60, 65, 70, 75, 80]
    assert len(result) == len(sequences)
    for prediction in result.predictions:
        assert set(prediction.keys()) == {f"prob_t{t}" for t in result.thresholds}
        assert prediction.thermophilicity in {"mesophilic", "thermophilic", "hyperthermophilic", "undetermined"}
    # Batching sorts by length; the long sequence must still land at its own index.
    assert result.predictions[1]["prob_t40"] == pytest.approx(_AACAS12B_UPSTREAM["prob_t40"], abs=_UPSTREAM_ATOL)
    assert_metrics_in_spec(result)


@pytest.mark.benchmark("temstapro-predict")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_temstapro_predict_benchmark(request):
    """Benchmark temstapro-predict on 100 sequences of length 300 (cold + warm)."""
    sequences = random_protein_sequences(n=100, length=300, seed=4)
    inputs = TemStaProPredictInput(sequences=sequences)
    result = benchmark_twice(request, "temstapro", lambda: run_temstapro_predict(inputs, TemStaProPredictConfig()))
    assert result.tool_id == "temstapro-predict"
    assert len(result) == 100
    assert_metrics_in_spec(result)
