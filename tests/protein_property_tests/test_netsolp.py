"""Tests for the NetSolP solubility and usability prediction toolkit.

Input validation, the install resolver, the alphabet unpickler and the tokenizer run without
NetSolP. The execution tests are marked ``uses_env`` and skip cleanly when no NetSolP install is
resolvable, since proto-tools never downloads it.
"""

import importlib
import io
import pickle
import subprocess
import sys
import types
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.tools import NetSolPPredictConfig, NetSolPPredictInput, run_netsolp_predict
from proto_tools.tools.protein_property.netsolp.netsolp_predict import MAX_RESIDUES, example_input
from tests.conftest import benchmark_twice, random_protein_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

# The standalone run.py imports the worker-injected ``standalone_helpers`` package, which only sits
# on sys.path inside a tool venv. Add its source dir so the resolver and tokenizer can be imported.
sys.path.insert(0, str(Path(next(iter(_shs.__path__)))))
_standalone_run = importlib.import_module("proto_tools.tools.protein_property.netsolp.standalone.run")

# ── Constants ────────────────────────────────────────────────────────────────

_LEPTIN, _INTEGRASE = example_input().sequences
# A fake fair-esm alphabet with the ESM-1b special-token layout (BOS and EOS, padding 1).
_FAKE_ALPHABET_STATE = {
    "tok_to_idx": {"<cls>": 0, "<pad>": 1, "<eos>": 2, "<unk>": 3, "A": 4, "C": 5, "X": 6},
    "unk_idx": 3,
    "padding_idx": 1,
    "cls_idx": 0,
    "eos_idx": 2,
    "prepend_bos": True,
    "append_eos": True,
}

# ── Input validation ─────────────────────────────────────────────────────────


def test_input_single_string_normalizes_to_list():
    """A single sequence string becomes a one-element list."""
    assert NetSolPPredictInput(sequences=_LEPTIN).sequences == [_LEPTIN]


def test_input_rejects_lowercase_and_names_the_index():
    """Lowercase residues are rejected with the offending sequence's index."""
    with pytest.raises(ValueError, match=r"sequences\[1\]: invalid character"):
        NetSolPPredictInput(sequences=[_LEPTIN, "mktayiak"])


def test_input_rejects_empty_sequence():
    """An empty sequence is rejected rather than scored."""
    with pytest.raises(ValueError, match=r"sequences\[0\]: cannot be empty"):
        NetSolPPredictInput(sequences=[""])


def test_input_accepts_esm_ambiguity_codes():
    """X, B, Z, U and O are in the ESM alphabet and are accepted."""
    assert NetSolPPredictInput(sequences=["MKXBZUO"]).sequences == ["MKXBZUO"]


# ── Standalone helpers ───────────────────────────────────────────────────────


def test_resolve_install_rejects_explicit_dir_without_models(tmp_path):
    """An explicit netsolp_dir without models/ fails naming the config field."""
    with pytest.raises(FileNotFoundError, match=r"config\.netsolp_dir"):
        _standalone_run.resolve_install(str(tmp_path))


def test_resolve_install_rejects_bad_env_var(tmp_path, monkeypatch):
    """A NETSOLP_HOME that holds no install fails instead of falling through to the cache."""
    monkeypatch.setenv("NETSOLP_HOME", str(tmp_path))
    with pytest.raises(FileNotFoundError, match=r"\$NETSOLP_HOME"):
        _standalone_run.resolve_install(None)


def _fake_alphabet_pickle(monkeypatch):
    """Pickle a stand-in ``esm.data.Alphabet`` the way the NetSolP package stores its alphabet."""
    esm_pkg = types.ModuleType("esm")
    esm_data = types.ModuleType("esm.data")
    alphabet_cls = type("Alphabet", (), {"__module__": "esm.data"})
    esm_data.Alphabet = alphabet_cls  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "esm", esm_pkg)
    monkeypatch.setitem(sys.modules, "esm.data", esm_data)
    alphabet = alphabet_cls()
    alphabet.__dict__.update(_FAKE_ALPHABET_STATE)
    return pickle.dumps(alphabet)


def test_alphabet_unpickler_loads_esm_alphabet_without_fair_esm(monkeypatch):
    """The pickled fair-esm alphabet loads into the local stand-in class."""
    data = _fake_alphabet_pickle(monkeypatch)
    alphabet = _standalone_run._AlphabetUnpickler(io.BytesIO(data)).load()
    assert isinstance(alphabet, _standalone_run._Alphabet)
    assert alphabet.get_idx("A") == 4
    assert alphabet.get_idx("W") == 3


def test_alphabet_unpickler_refuses_other_classes():
    """Any class other than the alphabet is refused, so the pickle cannot run code."""
    with pytest.raises(pickle.UnpicklingError, match="Unexpected class"):
        _standalone_run._AlphabetUnpickler(io.BytesIO(pickle.dumps(subprocess.Popen))).load()


def test_encode_matches_batch_converter_layout(monkeypatch):
    """Tokens are BOS + residues + EOS, and the mask is True on residues only."""
    data = _fake_alphabet_pickle(monkeypatch)
    alphabet = _standalone_run._AlphabetUnpickler(io.BytesIO(data)).load()

    encoded = _standalone_run.encode("ACW", alphabet)

    assert encoded["tokens"].tolist() == [[0, 4, 5, 3, 2]]
    assert encoded["lengths"].tolist() == [3]
    assert encoded["mask"].tolist() == [[False, True, True, True, False]]


# ---------------------------------------------------------------------------
# Integration tests (require a local NetSolP-1.0 install)
# ---------------------------------------------------------------------------


def _require_netsolp():
    """Skip the test when no NetSolP install is resolvable on this host."""
    try:
        _standalone_run.resolve_install(None)
    except FileNotFoundError:
        pytest.skip("NetSolP not installed; see the netsolp toolkit SETUP.md to provision it")


@pytest.mark.uses_env
def test_netsolp_predict_basic_execution():
    """The default distilled model returns one in-spec solubility per sequence."""
    _require_netsolp()
    result = run_netsolp_predict(example_input(), NetSolPPredictConfig())

    assert result.success
    assert result.tool_id == "netsolp-predict"
    assert len(result.results) == 2
    for prediction, sequence in zip(result.results, example_input().sequences, strict=True):
        assert 0.0 <= prediction.solubility <= 1.0
        assert "usability" not in prediction
        assert prediction.solubility_per_fold is None
        assert prediction.sequence_length == len(sequence)
        assert not prediction.truncated
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
def test_netsolp_predict_ensemble_reports_the_mean_of_its_folds():
    """The ESM12 ensemble's score is the mean of its five fold probabilities, for both labels."""
    _require_netsolp()
    config = NetSolPPredictConfig(model_type="esm12", prediction_type="both")
    result = run_netsolp_predict(NetSolPPredictInput(sequences=[_LEPTIN]), config)

    prediction = result.results[0]
    for target in ("solubility", "usability"):
        folds = getattr(prediction, f"{target}_per_fold")
        assert len(folds) == 5
        assert prediction[target] == pytest.approx(sum(folds) / 5, abs=1e-9)
    assert prediction.primary_metric == "solubility"


@pytest.mark.uses_env
def test_netsolp_predict_usability_only_sets_usability_primary():
    """With only usability requested, it is the primary metric and solubility is absent."""
    _require_netsolp()
    config = NetSolPPredictConfig(prediction_type="usability")
    result = run_netsolp_predict(NetSolPPredictInput(sequences=[_INTEGRASE]), config)

    prediction = result.results[0]
    assert "solubility" not in prediction
    assert prediction.primary_value == prediction.usability


@pytest.mark.uses_env
def test_netsolp_predict_truncates_past_1022_residues():
    """A sequence longer than 1022 residues scores the same as its first 1022 residues."""
    _require_netsolp()
    long_sequence = (_LEPTIN + _INTEGRASE) * 4
    assert len(long_sequence) > MAX_RESIDUES
    result = run_netsolp_predict(
        NetSolPPredictInput(sequences=[long_sequence, long_sequence[:MAX_RESIDUES]]), NetSolPPredictConfig()
    )

    full, prefix = result.results
    assert full.truncated
    assert not prefix.truncated
    assert full.solubility == pytest.approx(prefix.solubility, abs=1e-9)


@pytest.mark.uses_env
def test_netsolp_misconfigured_install_error_names_the_config_field(tmp_path):
    """An explicit netsolp_dir that holds no install fails naming the field."""
    _require_netsolp()
    config = NetSolPPredictConfig(netsolp_dir=str(tmp_path / "no-such-install"))

    with pytest.raises((FileNotFoundError, subprocess.CalledProcessError)) as excinfo:
        run_netsolp_predict(NetSolPPredictInput(sequences=[_LEPTIN]), config)

    message = "\n".join(str(part) for part in (excinfo.value, getattr(excinfo.value, "stderr", None)) if part)
    assert "netsolp_dir" in message


@pytest.mark.uses_env
def test_netsolp_predict_export_csv_and_json(tmp_path):
    """Export writes one CSV row per sequence plus a header, and a JSON dump."""
    _require_netsolp()
    result = run_netsolp_predict(example_input(), NetSolPPredictConfig(prediction_type="both"))

    result.export(name="netsolp", export_path=tmp_path, file_format="csv")
    result.export(name="netsolp", export_path=tmp_path, file_format="json")

    rows = (tmp_path / "netsolp.csv").read_text().strip().splitlines()
    assert rows[0] == "index,sequence_length,truncated,solubility,usability"
    assert len(rows) == 3
    assert (tmp_path / "netsolp.json").stat().st_size > 0


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("netsolp-predict")
@pytest.mark.slow
@pytest.mark.uses_env
def test_netsolp_predict_benchmark(request: pytest.FixtureRequest):
    """Benchmark distilled solubility and usability on a batch of 300-residue proteins (cold + warm)."""
    _require_netsolp()
    sequences = random_protein_sequences(32, 300, seed=0)
    config = NetSolPPredictConfig(prediction_type="both")

    result = benchmark_twice(
        request,
        "netsolp",
        lambda: run_netsolp_predict(NetSolPPredictInput(sequences=sequences), config),
    )

    assert result.tool_id == "netsolp-predict"
    assert len(result.results) == len(sequences)
    assert all(0.0 <= prediction.usability <= 1.0 for prediction in result.results)
