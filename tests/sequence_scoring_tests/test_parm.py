"""Tests for PARM promoter activity scoring."""

import importlib.util
import math
import os
import re
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.tools import PARM_CELL_TYPES, PARMScoreConfig, PARMScoreInput, run_parm_score
from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_REPO = Path(__file__).parents[2]
_STANDALONE = _REPO / "proto_tools/tools/sequence_scoring/parm/standalone"
_HELPERS_SOURCE = _REPO / "proto_tools/utils/standalone_helpers_source"


def _load_parm_worker(monkeypatch):
    """Import the standalone worker from its real path; it imports torch only when scoring."""
    monkeypatch.syspath_prepend(str(_HELPERS_SOURCE))
    spec = importlib.util.spec_from_file_location("_parm_test_worker", _STANDALONE / "inference.py")
    assert spec is not None and spec.loader is not None
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    return worker


def _stage_models(root: Path, cells, folds: int = 5) -> None:
    for cell in cells:
        (root / cell).mkdir(parents=True)
        for fold in range(folds):
            (root / cell / f"{cell}_fold{fold}.parm").write_bytes(b"")


def _run_setup(env_overrides: dict[str, str], tmp_path: Path) -> subprocess.CompletedProcess[str]:
    """Run setup.sh's staging precheck with the real shell helpers and a scratch PROTO_HOME."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("PROTO_")}
    env["PATH"] = f"{_HELPERS_SOURCE}{os.pathsep}{env.get('PATH', '')}"
    env["PROTO_HOME"] = str(tmp_path / "proto_home")
    env.update(env_overrides)
    return subprocess.run(
        ["bash", str(_STANDALONE / "setup.sh")], cwd=_STANDALONE, env=env, capture_output=True, text=True, check=False
    )


# ── Input and config validation ──────────────────────────────────────────────


def test_parm_input_normalizes_sequences() -> None:
    """A single string becomes a list; case and whitespace are normalized; N is upstream's padding base."""
    inputs = PARMScoreInput(sequences="acgt nACGT\n")

    assert inputs.sequences == ["ACGTNACGT"]
    assert len(inputs) == 1


def test_parm_input_rejects_characters_upstream_cannot_encode() -> None:
    """Upstream's one-hot table covers only A, C, G, T and N, so U and IUPAC codes are errors."""
    with pytest.raises(ValidationError, match="Invalid nucleotide characters in sequence: R, U"):
        PARMScoreInput(sequences=["ACGUR"])


def test_parm_input_rejects_sequences_longer_than_l_max() -> None:
    """Upstream refuses sequences over 600 bp; the wrapper rejects them rather than truncating."""
    assert PARMScoreInput(sequences=["A" * 600]).sequences == ["A" * 600]
    with pytest.raises(ValidationError, match="at most 600 bp; got 601 bp"):
        PARMScoreInput(sequences=["A" * 601])


def test_parm_config_normalizes_and_rejects_cell_types() -> None:
    """One cell type is accepted as a string; repeats and empty checkpoints are rejected."""
    assert PARMScoreConfig(cell_types="K562").cell_types == ["K562"]
    with pytest.raises(ValidationError, match="cell_types must be unique"):
        PARMScoreConfig(cell_types=["K562", "K562"])
    with pytest.raises(ValidationError, match="model_checkpoint cannot be empty"):
        PARMScoreConfig(model_checkpoint=" ")


def test_parm_run_dispatches_and_maps_scores(monkeypatch) -> None:
    """run_parm_score sends the requested cells and the fixed L_max, and maps rows back in order."""
    import proto_tools.tools.sequence_scoring.parm.parm_score as parm_score

    captured = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        captured.append((toolkit, payload))
        return {"scores": [{"HepG2": 3.0, "K562": 0.5}, {"HepG2": 0.0, "K562": 6.25}], "parm_version": "0.2.6"}

    monkeypatch.setattr(parm_score.ToolInstance, "dispatch", staticmethod(fake_dispatch))

    result = run_parm_score(
        PARMScoreInput(sequences=["ACGT" * 50, "GGCC" * 50]), PARMScoreConfig(cell_types=["HepG2", "K562"])
    )

    toolkit, payload = captured[0]
    assert toolkit == "parm"
    assert payload["cell_types"] == ["HepG2", "K562"]
    assert payload["max_length"] == 600
    assert payload["model_checkpoint"] == "parm"
    assert result.cell_types == ["HepG2", "K562"]
    assert dict(result.results[1].scores.items()) == {"HepG2": 0.0, "K562": 6.25}
    assert result.results[0].sequence_length == 200
    assert result.metadata["parm_version"] == "0.2.6"
    assert_metrics_in_spec(result)


# ── Staging: worker and setup.sh agree on the bundled models ─────────────────


def test_parm_setup_and_worker_check_every_cell_type(monkeypatch) -> None:
    """setup.sh checks, and the worker accepts, exactly the cell types the config offers."""
    setup = (_STANDALONE / "setup.sh").read_text()
    match = re.search(r'^PARM_CELLS="([^"]+)"', setup, re.MULTILINE)
    assert match, "setup.sh must list the bundled cell lines in PARM_CELLS"
    assert tuple(match.group(1).split()) == PARM_CELL_TYPES

    worker = _load_parm_worker(monkeypatch)
    assert worker.PARM_CELL_TYPES == PARM_CELL_TYPES


def test_parm_worker_resolves_bundled_and_custom_model_dirs(monkeypatch, tmp_path) -> None:
    """'parm' reads <root>/pre_trained_models/<cell>; any other value is a directory of <cell>/ folders."""
    worker = _load_parm_worker(monkeypatch)
    root = tmp_path / "PARM_checkout"
    _stage_models(root / "pre_trained_models", ["AGS", "K562"])
    custom = tmp_path / "my_models"
    _stage_models(custom, ["K562"])

    assert worker.model_dirs(root, "parm", ["K562", "AGS"]) == {
        "K562": root / "pre_trained_models" / "K562",
        "AGS": root / "pre_trained_models" / "AGS",
    }
    assert worker.model_dirs(root, str(custom), ["K562"]) == {"K562": custom / "K562"}
    with pytest.raises(FileNotFoundError, match="no HepG2 model folder"):
        worker.model_dirs(root, str(custom), ["HepG2"])
    with pytest.raises(FileNotFoundError, match="model directory does not exist"):
        worker.model_dirs(root, str(tmp_path / "missing"), ["K562"])


def test_parm_worker_fold_files_follow_upstream_rules(monkeypatch, tmp_path) -> None:
    """Folds are every .parm file, sorted; mixed model prefixes and empty folders are refused."""
    worker = _load_parm_worker(monkeypatch)
    _stage_models(tmp_path, ["K562"], folds=3)
    (tmp_path / "K562" / "notes.txt").write_text("not a fold")

    assert [p.name for p in worker.fold_files(tmp_path / "K562")] == [f"K562_fold{i}.parm" for i in range(3)]

    (tmp_path / "K562" / "HepG2_fold0.parm").write_bytes(b"")
    with pytest.raises(ValueError, match="different model prefixes"):
        worker.fold_files(tmp_path / "K562")
    (tmp_path / "empty").mkdir()
    with pytest.raises(ValueError, match=r"no model files \(.parm\)"):
        worker.fold_files(tmp_path / "empty")


def test_parm_setup_skips_when_nothing_is_staged(tmp_path) -> None:
    """With no staging and no variable, setup emits the skip sentinel and exits 64."""
    proc = _run_setup({}, tmp_path)

    assert proc.returncode == 64, proc.stderr
    assert "[proto-tools] ASSET_NOT_AVAILABLE: parm:repo" in proc.stderr


def test_parm_setup_fails_on_a_wrong_or_partial_staging(tmp_path) -> None:
    """A variable pointing at no package, or a package without every cell's models, is exit 1."""
    proc = _run_setup({"PROTO_PARM_WEIGHTS_DIR": str(tmp_path / "nowhere")}, tmp_path)
    assert proc.returncode == 1, proc.stderr
    assert "PROTO_PARM_WEIGHTS_DIR is set" in proc.stderr

    root = tmp_path / "PARM_checkout"
    (root / "PARM").mkdir(parents=True)
    for name in ("PARM_utils_load_model.py", "PARM_predict.py", "PARM_misc.py"):
        (root / "PARM" / name).write_text("")
    _stage_models(root / "pre_trained_models", [cell for cell in PARM_CELL_TYPES if cell != "U2OS"])
    proc = _run_setup({"PROTO_PARM_WEIGHTS_DIR": str(root)}, tmp_path)
    assert proc.returncode == 1, proc.stderr
    assert "no pre-trained models for: U2OS" in proc.stderr


# ---------------------------------------------------------------------------
# Integration tests


@pytest.mark.uses_env
def test_parm_score_example_input() -> None:
    """The default config scores upstream's example promoters in all nine cell lines."""
    from proto_tools.tools.sequence_scoring.parm.parm_score import example_input

    inputs = example_input()
    result = run_parm_score(inputs, PARMScoreConfig())

    assert result.success
    assert result.tool_id == "parm-score"
    assert len(result) == len(inputs.sequences)
    assert result.cell_types == list(PARM_CELL_TYPES)
    for item in result:
        values = [item.scores[cell] for cell in PARM_CELL_TYPES]
        assert all(math.isfinite(value) and value >= 0.0 for value in values)
    # Both are active promoters in upstream's README example, so neither is scored as inactive.
    assert all(item.scores["K562"] > 1.0 for item in result)
    assert_metrics_in_spec(result)
    validate_output(result)


@pytest.mark.uses_env
def test_parm_score_is_independent_of_batching_and_cell_order() -> None:
    """Every sequence is padded to 600 bp, so batch size and cell order leave the scores unchanged."""
    from proto_tools.tools.sequence_scoring.parm.parm_score import example_input

    sequences = [*example_input().sequences, "ACGTN" * 46]
    one = run_parm_score(
        PARMScoreInput(sequences=sequences), PARMScoreConfig(cell_types=["K562", "HepG2"], batch_size=1)
    )
    many = run_parm_score(
        PARMScoreInput(sequences=sequences), PARMScoreConfig(cell_types=["HepG2", "K562"], batch_size=8)
    )

    for a, b in zip(one, many, strict=True):
        for cell in ("K562", "HepG2"):
            assert a.scores[cell] == pytest.approx(b.scores[cell], abs=1e-5)


# ── Benchmarks ───────────────────────────────────────────────────────────────


@pytest.mark.benchmark("parm-score")
@pytest.mark.slow
@pytest.mark.uses_env
def test_parm_score_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark parm-score on 1000 random 230 bp promoter cores in three cell lines (cold + warm)."""
    sequences = random_dna_sequences(n=1000, length=230, seed=0)
    config = PARMScoreConfig(cell_types=["AGS", "HepG2", "K562"])

    result = benchmark_twice(request, "parm", lambda: run_parm_score(PARMScoreInput(sequences=sequences), config))
    validate_output(result)
    assert_metrics_in_spec(result)

    assert result.tool_id == "parm-score"
    assert len(result.results) == 1000
    assert result.cell_types == ["AGS", "HepG2", "K562"]
    for item in result:
        assert all(math.isfinite(item.scores[cell]) and item.scores[cell] >= 0.0 for cell in result.cell_types)
