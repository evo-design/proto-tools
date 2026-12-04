"""Tests for the SignalP 6.0 signal peptide prediction toolkit.

Input validation, the record-to-prediction mapping, export, and the staged-package resolver run
without SignalP. The execution tests are marked ``uses_env`` and skip cleanly when no SignalP 6.0
package is staged.

SignalP's academic license forbids publishing benchmark results to third parties, so nothing
here commits a table of real scores. The integration tests assert structural and relational
properties, and parity with the package's own ``signalp6`` command line.
"""

import csv
import importlib
import subprocess
import sys
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.tools import SignalP6Config, SignalP6Input, SignalP6Output, run_signalp6_predict
from proto_tools.tools.protein_property.signalp6.signalp6_predict import example_input, prediction_from_record
from proto_tools.utils import run_in_env
from tests.conftest import benchmark_twice, random_protein_sequences

# The standalone worker imports the worker-injected ``standalone_helpers`` package, which only
# sits on sys.path inside a tool venv. Add its source dir so the resolver can be imported for the
# resolver tests and the integration skip guard.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_inference = importlib.import_module("proto_tools.tools.protein_property.signalp6.standalone.inference")

# ── Constants ────────────────────────────────────────────────────────────────

# Human preproinsulin (P01308): signal peptide 1-24.
_PREPROINSULIN = "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQ"
# Human ubiquitin (P0CG47, first chain): cytosolic, no signal peptide.
_UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

_SIX = [0.05, 0.80, 0.10, 0.03, 0.01, 0.01]


def _record(probs, site=-1, site_prob=0.0):
    """A worker record with the given class probabilities and cleavage site."""
    return {"global_probs": probs, "cleavage_site": site, "cleavage_site_probability": site_prob}


def _stage_package(root, models=("models/distilled_model_signalp6.pt",)):
    """Create a minimal fake signalp-6-package layout under ``root``."""
    (root / "signalp").mkdir(parents=True)
    (root / "setup.py").write_text("")
    (root / "signalp" / "predict.py").write_text("")
    for model in models:
        (root / model).parent.mkdir(parents=True, exist_ok=True)
        (root / model).write_text("")
    return root


# ── Input validation ─────────────────────────────────────────────────────────


def test_input_single_string_normalizes_to_list():
    """A single sequence string becomes a one-element list."""
    assert SignalP6Input(sequences=_UBIQUITIN).sequences == [_UBIQUITIN]


def test_input_rejects_lowercase_with_position():
    """Lowercase residues are rejected rather than silently read as X, naming the first position."""
    with pytest.raises(ValueError, match="starting at position 3"):
        SignalP6Input(sequences=["MKatkl"])


def test_input_rejects_empty_sequence():
    """An empty string in the list is rejected with its index."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: cannot be empty"):
        SignalP6Input(sequences=[_UBIQUITIN, ""])


def test_input_accepts_signalp_extended_alphabet():
    """X, U, B, Z and O are in SignalP's tokenizer vocabulary and are accepted."""
    assert SignalP6Input(sequences=["MXUBZOK"]).sequences == ["MXUBZOK"]


# ── Record mapping ───────────────────────────────────────────────────────────


def test_prediction_from_record_other_reports_all_six_types():
    """For organism 'other', all six probabilities are reported and the argmax is the label."""
    prediction = prediction_from_record(_record(_SIX, site=22, site_prob=0.9), "other")
    assert prediction.prediction == "SP"
    assert list(prediction.probabilities) == ["OTHER", "SP", "LIPO", "TAT", "TATLIPO", "PILIN"]
    assert prediction.cleavage_site == 22
    assert prediction.cleavage_site_probability == pytest.approx(0.9)
    assert prediction["signal_peptide_probability"] == pytest.approx(0.95)


def test_prediction_from_record_eukarya_reports_two_types():
    """For eukarya the worker has merged every SP type into Sec/SPI; only OTHER and SP are reported."""
    prediction = prediction_from_record(_record([0.3, 0.7, 0.0, 0.0, 0.0, 0.0], site=24, site_prob=0.8), "eukarya")
    assert prediction.probabilities == {"OTHER": pytest.approx(0.3), "SP": pytest.approx(0.7)}
    assert prediction.prediction == "SP"


def test_prediction_from_record_no_site_maps_to_none():
    """A cleavage site of -1 (no signal peptide) yields None for both cleavage fields."""
    prediction = prediction_from_record(_record([0.99, 0.01, 0, 0, 0, 0], site=-1, site_prob=0.0), "other")
    assert prediction.prediction == "OTHER"
    assert prediction.cleavage_site is None
    assert prediction.cleavage_site_probability is None


def test_prediction_from_record_tie_takes_the_first_type():
    """Ties resolve to the earlier column, as numpy's argmax does in SignalP."""
    prediction = prediction_from_record(_record([0.5, 0.5, 0, 0, 0, 0]), "other")
    assert prediction.prediction == "OTHER"


# ── Export ───────────────────────────────────────────────────────────────────


def test_export_csv_has_one_row_per_sequence(tmp_path):
    """The CSV has one index-aligned row per sequence and blank cells for types not reported."""
    output = SignalP6Output(
        predictions=[
            prediction_from_record(_record(_SIX, site=22, site_prob=0.9), "other"),
            prediction_from_record(_record([0.9, 0.1, 0, 0, 0, 0]), "eukarya"),
        ],
        signalp_version="6.0h",
    )
    output.export(name="preds", export_path=tmp_path, file_format="csv")
    rows = list(csv.DictReader((tmp_path / "preds.csv").open()))
    assert [row["index"] for row in rows] == ["0", "1"]
    assert rows[0]["cleavage_site"] == "22"
    assert rows[1]["p_LIPO"] == ""
    assert rows[1]["cleavage_site"] == ""


# ── Staged-package resolver ──────────────────────────────────────────────────


def test_resolver_uses_signalp6_home(tmp_path, monkeypatch):
    """SIGNALP6_HOME pointing at a package root is used as-is."""
    root = _stage_package(tmp_path / "signalp-6-package")
    monkeypatch.setenv("SIGNALP6_HOME", str(root))
    assert _inference.resolve_package_root() == str(root)


def test_resolver_rejects_a_wrong_signalp6_home(tmp_path, monkeypatch):
    """A SIGNALP6_HOME that is not a package root is an error, not a fall-through."""
    monkeypatch.setenv("SIGNALP6_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"not a SignalP 6\.0 package root"):
        _inference.resolve_package_root()


def test_resolver_rejects_a_wrong_weights_dir_override(tmp_path, monkeypatch):
    """An explicit PROTO_SIGNALP6_WEIGHTS_DIR without a package is an error."""
    monkeypatch.delenv("SIGNALP6_HOME", raising=False)
    monkeypatch.setenv("PROTO_SIGNALP6_WEIGHTS_DIR", str(tmp_path / "empty"))
    with pytest.raises(FileNotFoundError, match="PROTO_SIGNALP6_WEIGHTS_DIR"):
        _inference.resolve_package_root()


def test_resolver_finds_the_package_in_the_managed_cache(tmp_path, monkeypatch):
    """With no variable set, a package copied into PROTO_MODEL_CACHE/signalp6/weights is found."""
    monkeypatch.delenv("SIGNALP6_HOME", raising=False)
    monkeypatch.delenv("PROTO_SIGNALP6_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path))
    root = _stage_package(tmp_path / "signalp6" / "weights")
    assert _inference.resolve_package_root() == str(root)


def test_resolver_unprovisioned_names_the_download_page(tmp_path, monkeypatch):
    """Nothing staged raises an error pointing at DTU's request page."""
    monkeypatch.delenv("SIGNALP6_HOME", raising=False)
    monkeypatch.delenv("PROTO_SIGNALP6_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"services\.healthtech\.dtu\.dk"):
        _inference.resolve_package_root()


def test_model_path_searches_models_then_installed_weights_dir(tmp_path):
    """Mode weights are found in models/ (as shipped) or signalp/model_weights/ (added modes)."""
    root = _stage_package(tmp_path, models=("signalp/model_weights/ensemble_model_signalp6.pt",))
    assert _inference.resolve_model_path(str(root), "slow").endswith("signalp/model_weights/ensemble_model_signalp6.pt")


def test_model_path_missing_mode_names_the_file(tmp_path):
    """A mode whose weights are not staged raises an error naming the missing file."""
    root = _stage_package(tmp_path)
    with pytest.raises(FileNotFoundError, match="sequential_models_signalp6"):
        _inference.resolve_model_path(str(root), "slow-sequential")


# ---------------------------------------------------------------------------
# Integration tests (require a staged, license-gated SignalP 6.0 package)
# ---------------------------------------------------------------------------


def _require_signalp6():
    """Skip the test when no SignalP 6.0 package is staged on this host."""
    try:
        _inference.resolve_package_root()
    except FileNotFoundError:
        pytest.skip("SignalP 6.0 not staged; see the signalp6 toolkit SETUP.md to provision it")


@pytest.mark.uses_env
def test_signalp6_predict_basic_execution():
    """The example input gives an index-aligned prediction per sequence with a version."""
    _require_signalp6()
    inputs = example_input()
    result = run_signalp6_predict(inputs, SignalP6Config())

    assert result.success
    assert result.tool_id == "signalp6-predict"
    assert result.signalp_version
    assert len(result.predictions) == len(inputs.sequences)
    for prediction in result.predictions:
        assert sum(prediction.probabilities.values()) == pytest.approx(1.0, abs=1e-3)
        assert 0.0 <= prediction["signal_peptide_probability"] <= 1.0


@pytest.mark.uses_env
def test_signalp6_predict_secretory_versus_cytosolic_eukarya():
    """Preproinsulin gets a Sec/SPI signal peptide ending at residue 24; ubiquitin gets none."""
    _require_signalp6()
    result = run_signalp6_predict(
        SignalP6Input(sequences=[_PREPROINSULIN, _UBIQUITIN]), SignalP6Config(organism="eukarya")
    )
    insulin, ubiquitin = result.predictions

    assert list(insulin.probabilities) == ["OTHER", "SP"]
    assert insulin.prediction == "SP"
    assert insulin.cleavage_site == 24
    assert ubiquitin.prediction == "OTHER"
    assert ubiquitin.cleavage_site is None
    assert insulin["signal_peptide_probability"] > ubiquitin["signal_peptide_probability"]


@pytest.mark.uses_env
def test_signalp6_predict_reads_only_the_first_70_residues():
    """Residues past position 70 cannot change the prediction, and batch size does not either."""
    _require_signalp6()
    truncated = _PREPROINSULIN[:70]
    sequences = [_PREPROINSULIN, truncated, _PREPROINSULIN + "GGSGGS" * 20]
    one = run_signalp6_predict(SignalP6Input(sequences=sequences), SignalP6Config(batch_size=1))
    many = run_signalp6_predict(SignalP6Input(sequences=sequences), SignalP6Config(batch_size=10))

    # Batch composition changes float accumulation order, so probabilities agree to ~1e-6, not bitwise.
    reference = one.predictions[0]
    for prediction in [*one.predictions, *many.predictions]:
        assert prediction.prediction == reference.prediction
        assert prediction.cleavage_site == reference.cleavage_site
        for name, value in reference.probabilities.items():
            assert prediction.probabilities[name] == pytest.approx(value, abs=1e-5)


@pytest.mark.uses_env
def test_signalp6_predict_missing_mode_fails_with_the_file_name():
    """Requesting a mode whose weights are not staged fails naming the missing weights."""
    _require_signalp6()
    root = _inference.resolve_package_root()
    try:
        _inference.resolve_model_path(root, "slow-sequential")
    except FileNotFoundError:
        pass
    else:
        pytest.skip("this staged package includes the slow-sequential weights")
    with pytest.raises((FileNotFoundError, subprocess.CalledProcessError)) as excinfo:
        run_signalp6_predict(example_input(), SignalP6Config(mode="slow-sequential"))
    message = "\n".join(str(p) for p in (excinfo.value, getattr(excinfo.value, "stderr", None)) if p)
    assert "sequential_models_signalp6" in message


@pytest.mark.uses_env
def test_signalp6_worker_matches_the_upstream_command_line():
    """The worker reproduces the package's own signalp6 CLI summary table for both organisms."""
    _require_signalp6()
    check = Path(__file__).resolve().parent / "_signalp6_cli_env_check.py"
    output = run_in_env("signalp6", script=str(check), timeout=1800)
    assert "SIGNALP6_CLI_PARITY_OK" in output, output


@pytest.mark.benchmark("signalp6-predict")
@pytest.mark.slow
@pytest.mark.uses_env
def test_signalp6_predict_benchmark(request: pytest.FixtureRequest):
    """Benchmark a batch of full-length proteins with the fast model (cold + warm)."""
    _require_signalp6()
    sequences = random_protein_sequences(128, 300, seed=0)

    result = benchmark_twice(
        request,
        "signalp6",
        lambda: run_signalp6_predict(SignalP6Input(sequences=sequences), SignalP6Config()),
    )

    assert result.tool_id == "signalp6-predict"
    assert len(result.predictions) == len(sequences)
