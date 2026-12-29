"""tests/structure_prediction_tests/test_opendde_v2.py.

Tests for OpenDDE-v2 all-atom structure prediction (``opendde-v2-prediction``).

Input JSON building, MSA path writing and the metric spec are shared with ``opendde`` and covered by
``test_opendde.py``; this file covers the v2 worker, config and dispatch.
"""

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

from proto_tools.entities.structures import BFactorType, is_valid_structure
from proto_tools.tools import (
    Chain,
    OpenDDEV2Config,
    OpenDDEV2Input,
    run_opendde_v2_prediction,
)
from proto_tools.tools.structure_prediction import Complex
from tests._structure_fixtures import synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.structure_prediction_tests._fasta_helpers import load_benchmark_complex
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_persistent_tool = make_persistent_fixture("opendde_v2")

_STANDALONE_DIR = (
    Path(__file__).resolve().parents[2] / "proto_tools" / "tools" / "structure_prediction" / "opendde_v2" / "standalone"
)
# Cro repressor from bacteriophage lambda, a short, well-folded test protein.
_CRO_SEQUENCE = "MQTQNNSREKQAAALERLFLSCFLKDPVPKPLQEGTCDDVLCRELLNESETHLVQSIFRKESKVPGA"
# A short, foldable peptide for GPU smoke tests.
_TINY_PEPTIDE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
_METRICS = {"avg_plddt": 0.912, "ptm": 0.85, "iptm": 0.4, "gpde": 1.2, "ranking_score": 0.77, "has_clash": False}
_PAE = [[0.0, 1.5], [1.5, 0.0]]


# ── Worker: checkpoint resolution ────────────────────────────────────────────


@pytest.fixture
def standalone_module(monkeypatch):
    """Load the standalone ``inference.py`` with the shared helpers real workers use."""
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_opendde_v2_si_for_tests", _STANDALONE_DIR / "inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def worker_model(standalone_module, tmp_path):
    """An ``OpenDDEV2Model`` rooted at ``tmp_path`` with both bundled checkpoints present."""
    (tmp_path / "checkpoint").mkdir()
    for rel in standalone_module._BUNDLED_CHECKPOINTS.values():
        (tmp_path / rel).write_bytes(b"")
    model = standalone_module.OpenDDEV2Model()
    model.root_dir = str(tmp_path)
    model._loaded = True
    return model


def test_opendde_v2_explicit_checkpoint_path_is_passed_through(worker_model, tmp_path):
    """A model_checkpoint that is not a bundled name is used as a path to a custom checkpoint."""
    custom = tmp_path / "custom.pt"
    custom.write_bytes(b"")
    assert worker_model._resolve_checkpoint(str(custom)) == str(custom)


@pytest.mark.parametrize(
    ("model_checkpoint", "undownloaded"),
    [("opendde_v1", None), ("opendde_abag", None), ("/nonexistent/custom.pt", None), ("opendde_v2_co", True)],
)
def test_opendde_v2_unknown_checkpoint_raises(worker_model, tmp_path, model_checkpoint, undownloaded):
    """v1 names, missing paths and undownloaded bundled checkpoints fail clearly instead of loading other weights."""
    if undownloaded:
        (tmp_path / "checkpoint" / f"{model_checkpoint}.pt").unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        worker_model._resolve_checkpoint(model_checkpoint)


def test_opendde_v2_bundled_checkpoints_are_downloaded_by_setup(standalone_module):
    """Every bundled checkpoint the resolver can select is fetched by setup.sh to the path it reads."""
    setup = (_STANDALONE_DIR / "setup.sh").read_text()
    for rel in standalone_module._BUNDLED_CHECKPOINTS.values():
        assert f"${{CKPT_DIR}}/{Path(rel).name}" in setup, f"setup.sh does not download bundled checkpoint {rel}"


@pytest.mark.parametrize(
    ("model_checkpoint", "device", "expected_device"),
    [("opendde_v2", "cuda:1", "cuda"), ("opendde_v2_co", "cpu", "cpu")],
)
def test_opendde_v2_predict_config_kwargs(worker_model, tmp_path, model_checkpoint, device, expected_device):
    """Both bundled checkpoints run the opendde_v2 architecture, with the call's arguments mapped through."""
    kwargs = worker_model._predict_config_kwargs(
        model_checkpoint=model_checkpoint,
        num_samples=3,
        num_steps=40,
        num_cycles=5,
        device=device,
    )
    assert kwargs == {
        "model_name": "opendde_v2",
        "load_checkpoint_path": str(tmp_path / "checkpoint" / f"{model_checkpoint}.pt"),
        "sample": 3,
        "step": 40,
        "cycle": 5,
        "device": expected_device,
    }


def test_opendde_v2_imports_upstream_only_after_resolving_its_root(tmp_path, monkeypatch, standalone_module):
    """OpenDDE reads OPENDDE_ROOT_DIR into module constants at import, so the root must be set first.

    Importing OpenDDE before ``load()`` binds its fallback root, where it would download the checkpoint again.
    """
    root = tmp_path / "weights"
    (root / "checkpoint").mkdir(parents=True)
    (root / "checkpoint" / "opendde_v2.pt").write_bytes(b"")
    fake = tmp_path / "fake_upstream" / "runner"
    fake.mkdir(parents=True)
    (fake / "__init__.py").write_text("")
    (fake / "inference.py").write_text("class InferenceRunner:\n    pass\ndef load_inference_jobs(path):\n    pass\n")
    (fake / "batch_inference.py").write_text(
        "import os\n"
        "ROOT_AT_IMPORT = os.environ.get('OPENDDE_ROOT_DIR')\n"
        "def build_predict_config(**kwargs):\n"
        "    raise RuntimeError('stop after import')\n"
        "def preprocess_input(*args, **kwargs):\n"
        "    raise AssertionError('not reached')\n"
    )
    monkeypatch.syspath_prepend(str(fake.parent))
    for name in ("runner", "runner.batch_inference", "runner.inference"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    # Setting OPENDDE_ROOT_DIR first records an undo, so teardown removes the root load() sets in this process
    monkeypatch.setenv("OPENDDE_ROOT_DIR", "")
    monkeypatch.delenv("OPENDDE_ROOT_DIR")
    helpers = sys.modules["standalone_helpers"]
    monkeypatch.setattr(helpers, "resolve_weights_dir", lambda toolkit: str(root))
    monkeypatch.setattr(helpers, "oom_guard", lambda *args, **kwargs: contextlib.nullcontext())

    with pytest.raises(RuntimeError, match="stop after import"):
        standalone_module.OpenDDEV2Model()(
            input_json_path=str(tmp_path / "in.json"),
            output_dir=str(tmp_path / "out"),
            job_name="j",
            model_checkpoint="opendde_v2",
            num_samples=1,
            num_steps=1,
            num_cycles=1,
            use_msa=False,
            seed=0,
            deterministic=False,
            device="cpu",
        )

    assert str(root) == sys.modules["runner.batch_inference"].ROOT_AT_IMPORT


def test_opendde_v2_held_runner_takes_each_calls_settings(worker_model, tmp_path, monkeypatch):
    """A second call reuses the loaded runner and applies its own output dir, seed, determinism, MSA and PAE flags."""
    built: list[object] = []
    seen: list[dict] = []

    class FakeRunner:
        def __init__(self, configs):
            built.append(self)
            self.configs = configs
            self.featurizer = types.SimpleNamespace(use_msa=configs.use_msa)
            self.dumper = types.SimpleNamespace(base_dir=configs.dump_dir, need_atom_confidence=False)
            self.error_dir = None

        def run_jobs(self, jobs):
            c = self.configs
            seen.append(
                {
                    "seed": c.seeds,
                    "deterministic": c.deterministic,
                    "use_msa": (c.use_msa, self.featurizer.use_msa),
                    "full_data": (c.need_atom_confidence, self.dumper.need_atom_confidence),
                    "dir": self.dumper.base_dir == c.dump_dir,
                }
            )
            out = Path(self.dumper.base_dir)
            _write_prediction_sample(out, seed=c.seeds[0], rank=0, score=0.5, chain_id="A", pae=_PAE)

    def build_predict_config(out_dir, **kwargs):
        return types.SimpleNamespace(dump_dir=out_dir, seeds=None, deterministic=False, use_msa=True, **kwargs)

    runner_pkg = types.ModuleType("runner")
    batch = types.ModuleType("runner.batch_inference")
    batch.build_predict_config = build_predict_config
    batch.preprocess_input = lambda path, out_dir, use_msa: path
    inference = types.ModuleType("runner.inference")
    inference.InferenceRunner = FakeRunner
    inference.load_inference_jobs = lambda path: []
    for name, module in (("runner", runner_pkg), ("runner.batch_inference", batch), ("runner.inference", inference)):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(sys.modules["standalone_helpers"], "oom_guard", lambda *a, **k: contextlib.nullcontext())

    input_json = tmp_path / "in.json"
    input_json.write_text(json.dumps([{"sequences": []}]))
    calls = [(1, False, False), (2, True, True)]
    for seed, deterministic, flag in calls:
        worker_model(
            input_json_path=str(input_json),
            output_dir=str(tmp_path / f"out{seed}"),
            job_name="job",
            model_checkpoint="opendde_v2",
            num_samples=1,
            num_steps=1,
            num_cycles=1,
            use_msa=flag,
            seed=seed,
            deterministic=deterministic,
            device="cpu",
            include_pae_matrix=flag,
        )

    assert len(built) == 1, "changing per-call settings must not reload the weights"
    assert seen == [
        {"seed": [s], "deterministic": d, "use_msa": (f, f), "full_data": (f, f), "dir": True} for s, d, f in calls
    ]


# ── Worker: result extraction ────────────────────────────────────────────────


def _write_prediction_sample(root, seed, rank, score, chain_id, pae=None):
    """Write OpenDDE's summary, CIF and (optionally) full-data files for one diffusion sample."""
    directory = root / "job" / f"seed_{seed}" / "predictions"
    directory.mkdir(parents=True, exist_ok=True)
    summary = {key: value for key, value in _METRICS.items() if key != "avg_plddt"}
    # Upstream writes mean pLDDT on 0-100; the worker divides, so _METRICS already holds 0-1.
    summary.update(plddt=_METRICS["avg_plddt"] * 100.0, ranking_score=score)
    (directory / f"job_summary_confidence_sample_{rank}.json").write_text(json.dumps(summary))
    cif = synthetic_cif([chain_id])
    (directory / f"job_sample_{rank}.cif").write_text(cif)
    if pae is not None:
        (directory / f"job_full_data_sample_{rank}.json").write_text(json.dumps({"token_pair_pae": pae}))
    return cif


@pytest.mark.parametrize("include_pae_matrix", [False, True])
def test_opendde_v2_extracts_the_best_ranked_sample(standalone_module, tmp_path, include_pae_matrix):
    """The highest ranking_score wins across seeds, and PAE is read only from the winner when requested."""
    _write_prediction_sample(tmp_path, seed=101, rank=0, score=0.2, chain_id="A", pae=[[9.0]])
    winner_cif = _write_prediction_sample(
        tmp_path, seed=102, rank=1, score=0.8, chain_id="B", pae=_PAE if include_pae_matrix else None
    )

    output = standalone_module._extract_structure_and_scores(str(tmp_path), include_pae_matrix=include_pae_matrix)

    assert output["structure_cif_output"] == winner_cif
    metrics = output["metrics"]
    assert metrics["ranking_score"] == pytest.approx(0.8)
    assert metrics["avg_plddt"] == pytest.approx(0.912)
    if include_pae_matrix:
        assert metrics["pae"] == _PAE
        assert metrics["avg_pae"] == pytest.approx(0.75)
    else:
        assert "pae" not in metrics
        assert "avg_pae" not in metrics


def test_opendde_v2_pae_request_without_full_data_raises(standalone_module, tmp_path):
    """include_pae_matrix fails clearly when the winning sample has no full-data file."""
    _write_prediction_sample(tmp_path, seed=101, rank=0, score=0.8, chain_id="A")
    with pytest.raises(FileNotFoundError, match="full-data file not found"):
        standalone_module._extract_structure_and_scores(str(tmp_path), include_pae_matrix=True)


# ── Config: cloud support gate ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("model_checkpoint", "supported"),
    [("opendde_v2", True), ("opendde_v2_co", True), ("/local/ckpt.pt", False)],
)
def test_opendde_v2_local_checkpoint_is_unavailable_on_any_remote(model_checkpoint, supported):
    """Bundled names run remotely; a local file exists only on this machine."""
    reason = OpenDDEV2Config(use_msa=False, model_checkpoint=model_checkpoint).remote_unsupported_reason("modal")
    assert (reason is None) is supported


# ── Dispatch / metric assembly (mocked worker) ───────────────────────────────


@pytest.mark.parametrize(("seed", "include_pae_matrix"), [(None, False), (7, True)])
def test_opendde_v2_run_dispatches_to_its_worker(monkeypatch, seed, include_pae_matrix):
    """Config reaches the opendde_v2 worker (deterministic only when seeded), and its reply becomes the structure."""
    payloads: list[tuple[str, dict]] = []
    metrics = dict(_METRICS, avg_pae=0.75, pae=_PAE) if include_pae_matrix else dict(_METRICS)

    def fake_dispatch(toolkit, input_data, **kwargs):
        payloads.append((toolkit, input_data))
        return {"structure_cif_output": synthetic_cif(["A"]), "metrics": metrics}

    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.opendde_v2.opendde_v2_prediction.ToolInstance.dispatch", fake_dispatch
    )

    result = run_opendde_v2_prediction(
        OpenDDEV2Input(complexes=[_CRO_SEQUENCE]),
        OpenDDEV2Config(
            use_msa=False,
            num_samples=2,
            num_steps=33,
            num_cycles=4,
            model_checkpoint="opendde_v2_co",
            include_pae_matrix=include_pae_matrix,
            seed=seed,
        ),
    )

    assert result.success
    assert result.tool_id == "opendde-v2-prediction"
    [(toolkit, payload)] = payloads
    assert toolkit == "opendde_v2"
    keys = ("num_samples", "num_steps", "num_cycles", "model_checkpoint", "use_msa", "deterministic")
    assert {k: payload[k] for k in keys} == {
        "num_samples": 2,
        "num_steps": 33,
        "num_cycles": 4,
        "model_checkpoint": "opendde_v2_co",
        "use_msa": False,
        "deterministic": seed is not None,
    }
    if seed is not None:
        assert payload["seed"] == seed
    structure = result.structures[0]
    assert structure.source == "opendde-v2-prediction"
    assert structure.b_factor_type == BFactorType.PLDDT
    assert ("pae" in structure.metrics) is include_pae_matrix
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_opendde_v2_reported_msa_depth_matches_data_config():
    """The MSA depth reported from opendde's constant matches the OpenDDE 2.0 data config."""
    from proto_tools.tools.structure_prediction.opendde.opendde import OPENDDE_MSA_DEPTH
    from proto_tools.utils import run_in_env

    code = "from opendde.config.data import data_configs\nprint(data_configs['msa']['msa_depth'])"
    assert int(run_in_env("opendde_v2", code=code, timeout=1800).strip().splitlines()[-1]) == OPENDDE_MSA_DEPTH


# ---------------------------------------------------------------------------
# Integration tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
@pytest.mark.parametrize(
    "model_checkpoint",
    ["opendde_v2", pytest.param("opendde_v2_co", marks=pytest.mark.pins_backend("reference"))],
)
def test_opendde_v2_folds_a_heterodimer(model_checkpoint):
    """Both bundled checkpoints fold a two-chain complex, reusing the loaded model for a second copy.

    The second copy runs on the held runner, which must write to its call's output dir, and gets the next seed.
    """
    complex_ = Complex(
        chains=[
            Chain(sequence=_TINY_PEPTIDE, entity_type="protein"),
            Chain(sequence=_CRO_SEQUENCE, entity_type="protein"),
        ]
    )
    result = run_opendde_v2_prediction(
        OpenDDEV2Input(complexes=[complex_, complex_]),
        OpenDDEV2Config(
            use_msa=False, num_samples=1, num_steps=50, num_cycles=3, seed=42, model_checkpoint=model_checkpoint
        ),
    )

    assert result.success
    assert result.tool_id == "opendde-v2-prediction"
    structure, second = result.structures
    assert second.num_chains == 2
    assert second.structure_cif != structure.structure_cif, "each complex gets a distinct seed"
    assert structure.num_chains == 2
    assert is_valid_structure(structure.structure_cif)
    assert structure.b_factor_type == BFactorType.PLDDT
    assert "pae" not in structure.metrics
    per_residue = structure.per_residue_plddt
    assert per_residue is not None
    assert sum(per_residue) / len(per_residue) == pytest.approx(structure.metrics["avg_plddt"], abs=0.05)
    assert_metrics_in_spec(result)


@pytest.mark.uses_gpu
def test_opendde_v2_pae_matrix_end_to_end():
    """include_pae_matrix yields a square per-token PAE matrix alongside the pLDDT B-factors."""
    result = run_opendde_v2_prediction(
        OpenDDEV2Input(complexes=[_TINY_PEPTIDE]),
        OpenDDEV2Config(
            use_msa=False,
            num_samples=1,
            num_steps=50,
            num_cycles=3,
            seed=42,
            include_pae_matrix=True,
        ),
    )

    assert result.success
    structure = result.structures[0]
    assert structure.b_factor_type == BFactorType.PLDDT
    pae = structure.metrics["pae"]
    assert isinstance(pae, list) and len(pae) == len(_TINY_PEPTIDE)
    assert all(len(row) == len(pae) for row in pae), "PAE matrix must be square (n_token x n_token)"
    assert 0.0 <= structure.metrics["avg_pae"] <= 32.0
    assert_metrics_in_spec(result)


# ── Benchmark ────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("opendde-v2-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_opendde_v2_benchmark(request):
    """Benchmark opendde-v2-prediction on the MfnG protein + L-tyrosine ligand with MSA (cold + warm).

    Single ~390-residue protein-ligand complex, a co-folding workload shared with the other
    AF3-family predictors. The MSA search is included because it is usually the dominant cost of a
    real fold. Cold pass measures weight load + first inference; warm pass measures inference only.
    """
    inputs = OpenDDEV2Input(complexes=[load_benchmark_complex("MfnG_and_ligand")])
    config = OpenDDEV2Config(use_msa=True, verbose=True)

    result = benchmark_twice(request, "opendde_v2", lambda: run_opendde_v2_prediction(inputs=inputs, config=config))

    assert result.success, "OpenDDE-v2 benchmark run failed"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    assert_metrics_in_spec(result)
