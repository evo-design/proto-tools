"""Tests for the DeepLoc 2.1 subcellular localization toolkit.

Input validation, the results-table parser, export and the setup precheck run without the
package; the execution tests run the tool and skip cleanly (asset not provisioned) when no
DeepLoc 2.1 package is staged.

DeepLoc's academic license forbids publishing benchmark results to third parties, so nothing
here commits real scores. The parser is fed a hand-written table, and the integration tests
assert structural properties and textbook biology (a secreted precursor is extracellular).
"""

import importlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

import proto_tools.utils.standalone_helpers_source as _shs
from proto_tools.tools import (
    DeepLoc2Config,
    DeepLoc2Input,
    DeepLoc2Output,
    DeepLoc2Prediction,
    run_deeploc2_predict,
)
from tests.conftest import benchmark_twice, random_protein_sequences

# The standalone inference.py imports the worker-injected ``standalone_helpers`` package, which only
# sits on sys.path inside a tool venv. Add its source dir so the parser can be imported here.
_HELPERS_DIR = Path(next(iter(_shs.__path__)))
sys.path.insert(0, str(_HELPERS_DIR))
_standalone = importlib.import_module("proto_tools.tools.protein_property.deeploc2.standalone.inference")

_SETUP_SH = Path(_standalone.__file__).with_name("setup.sh")

# Human insulin precursor (UniProt P01308): secreted, with a 24-residue signal peptide.
_INSULIN = (
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN"
)
# Human histone H4 (UniProt P62805): nuclear, no signal peptide.
_HISTONE_H4 = "MSGRGKGGKGLGKGGAKRHRKVLRDNIQGITKPAIRRLARRGGVKRISGLIYEETRGVLKVFLENVIRDAVTYTEHAKRKTVTAMDVVYALKRQGRTLYGFGG"

_HEADER = (
    "Protein_ID,Localizations,Signals,Membrane types,Cytoplasm,Nucleus,Extracellular,Cell membrane,Mitochondrion,"
    "Plastid,Endoplasmic reticulum,Lysosome/Vacuole,Golgi apparatus,Peroxisome,Peripheral,Transmembrane,"
    "Lipid anchor,Soluble"
)


def _write_results(tmp_path, *rows):
    path = tmp_path / "results_20260101-000000.csv"
    path.write_text("\n".join([_HEADER, *rows]) + "\n")
    return str(path)


# ── Input validation ─────────────────────────────────────────────────────────


def test_deeploc2_input_single_string_normalizes_to_list():
    assert DeepLoc2Input(sequences=_INSULIN).sequences == [_INSULIN]


def test_deeploc2_input_rejects_lowercase_residues():
    with pytest.raises(ValueError, match="invalid character"):
        DeepLoc2Input(sequences=["mkt"])


def test_deeploc2_input_rejects_empty_sequence():
    with pytest.raises(ValueError, match=r"sequences\[1\]: cannot be empty"):
        DeepLoc2Input(sequences=["MKT", ""])


def test_deeploc2_input_accepts_ambiguity_codes():
    assert DeepLoc2Input(sequences=["MKXBZUO"]).sequences == ["MKXBZUO"]


# ── Results parser ───────────────────────────────────────────────────────────


def test_parse_results_maps_rows_back_to_input_order(tmp_path):
    """Rows come back in DeepLoc's order and are re-keyed on the synthetic ids."""
    path = _write_results(
        tmp_path,
        "seq1,Nucleus,,Soluble,0.1,0.9,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.0,0.1,0.0,0.0,0.9",
        "seq0,Extracellular|Endoplasmic reticulum,Signal peptide,Soluble,"
        "0.2,0.1,0.7,0.2,0.1,0.0,0.6,0.4,0.2,0.0,0.3,0.06,0.1,0.8",
    )

    records = _standalone.parse_results(path, 2)

    assert records[0]["localizations"] == ["Extracellular", "Endoplasmic reticulum"]
    assert records[0]["signals"] == ["Signal peptide"]
    assert records[0]["localization_probabilities"]["Extracellular"] == 0.7
    assert records[0]["membrane_type_probabilities"]["Soluble"] == 0.8
    assert records[1]["localizations"] == ["Nucleus"]
    assert records[1]["signals"] == []


def test_parse_results_rejects_missing_row(tmp_path):
    path = _write_results(tmp_path, "seq0,Nucleus,,Soluble,0,0,0,0,0,0,0,0,0,0,0,0,0,0")
    with pytest.raises(ValueError, match=r"no row for input indices \[1\]"):
        _standalone.parse_results(path, 2)


def test_parse_results_rejects_unexpected_header(tmp_path):
    path = tmp_path / "results.csv"
    path.write_text("Protein_ID,Localizations\nseq0,Nucleus\n")
    with pytest.raises(ValueError, match="Unexpected DeepLoc results header"):
        _standalone.parse_results(str(path), 1)


# ── Export ───────────────────────────────────────────────────────────────────


def test_export_csv(tmp_path):
    prediction = DeepLoc2Prediction(
        localizations=["Nucleus", "Cytoplasm"],
        signals=[],
        membrane_types=["Soluble"],
        localization_probabilities={"Cytoplasm": 0.6, "Nucleus": 0.9},
        membrane_type_probabilities={"Soluble": 0.95},
    )
    output = DeepLoc2Output(predictions=[prediction])

    output._export_output(tmp_path / "pred", "csv")

    lines = (tmp_path / "pred.csv").read_text().splitlines()
    assert lines[0] == "index,localizations,signals,membrane_types,Cytoplasm,Nucleus,Soluble"
    assert lines[1] == "0,Nucleus|Cytoplasm,,Soluble,0.6,0.9,0.95"


# ── Setup precheck ───────────────────────────────────────────────────────────


def _run_setup(tmp_path, **env_overrides):
    env = {key: value for key, value in os.environ.items() if not key.startswith(("PROTO_", "DEEPLOC2_"))}
    env.update(PATH=f"{_HELPERS_DIR}{os.pathsep}{env.get('PATH', '')}", PROTO_MODEL_CACHE=str(tmp_path / "cache"))
    env.update(env_overrides)
    return subprocess.run(["bash", str(_SETUP_SH)], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)


def test_setup_unprovisioned_host_emits_asset_sentinel(tmp_path):
    result = _run_setup(tmp_path)
    assert result.returncode == 64
    assert "[proto-tools] ASSET_NOT_AVAILABLE: deeploc2:package" in result.stderr


def test_setup_wrong_explicit_path_fails(tmp_path):
    result = _run_setup(tmp_path, DEEPLOC2_HOME=str(tmp_path / "nowhere"))
    assert result.returncode == 1
    assert "not a DeepLoc 2.1 package root" in result.stderr


def test_setup_package_without_weights_fails(tmp_path):
    package = tmp_path / "deeploc2_package"
    (package / "DeepLoc2").mkdir(parents=True)
    for name in ("setup.py", "DeepLoc2/deeploc2.py", "DeepLoc2/model.py"):
        (package / name).write_text("")
    result = _run_setup(tmp_path, DEEPLOC2_HOME=str(tmp_path))
    assert result.returncode == 1
    assert "has no classifier weights" in result.stderr


# ---------------------------------------------------------------------------
# Integration tests (require a locally staged, license-gated DeepLoc 2.1 package)
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
def test_deeploc2_predict_basic_execution():
    """Each sequence gets one index-aligned prediction with all class probabilities."""
    result = run_deeploc2_predict(DeepLoc2Input(sequences=[_INSULIN, _HISTONE_H4]), DeepLoc2Config(device="cuda"))

    assert result.success
    assert result.tool_id == "deeploc2-predict"
    assert len(result.predictions) == 2
    for prediction in result.predictions:
        assert len(prediction.localization_probabilities) == 10
        assert len(prediction.membrane_type_probabilities) == 4
        assert all(0.0 <= p <= 1.0 for p in prediction.localization_probabilities.values())
        assert prediction.localizations
        assert prediction.membrane_types


@pytest.mark.uses_gpu
def test_deeploc2_predict_separates_secreted_from_nuclear():
    """The insulin precursor is extracellular with a signal peptide; histone H4 is nuclear."""
    insulin, histone = run_deeploc2_predict(
        DeepLoc2Input(sequences=[_INSULIN, _HISTONE_H4]), DeepLoc2Config(device="cuda")
    ).predictions

    assert "Extracellular" in insulin.localizations
    assert "Signal peptide" in insulin.signals
    assert "Nucleus" in histone.localizations
    assert "Signal peptide" not in histone.signals
    assert insulin.localization_probabilities["Extracellular"] > histone.localization_probabilities["Extracellular"]


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("deeploc2-predict")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_deeploc2_predict_benchmark(request: pytest.FixtureRequest):
    """Benchmark a batch of protein-length sequences with the Fast model (cold + warm)."""
    sequences = random_protein_sequences(64, 400, seed=0)

    result = benchmark_twice(
        request,
        "deeploc2",
        lambda: run_deeploc2_predict(DeepLoc2Input(sequences=sequences), DeepLoc2Config()),
    )

    assert result.tool_id == "deeploc2-predict"
    assert len(result.predictions) == len(sequences)
