"""Tests for Nucleo RNA structure prediction."""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from proto_tools.entities.complex import ChainModification
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools import Chain, NucleoConfig, NucleoInput, run_nucleo_prediction
from proto_tools.tools.structure_prediction import Complex
from tests._structure_fixtures import synthetic_cif
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

# Pre-miR-20a (PDB 9OBM), the upstream quickstart target.
_RNA = "GGUAGCACUAAAGUGCUUAUAGUGCAGGUAGUGUUUAGUUAUCUACUGCAUUAUGAGCACUUAAAGUACUGCC"
_TOOLKIT_DIR = Path(__file__).resolve().parents[2] / "proto_tools/tools/structure_prediction/nucleo"
_SUMMARY = {
    "plddt": 83.7,
    "ptm": 0.61,
    "ptm_rna": 0.58,
    "iptm": 0.0,
    "gpde": 1.4,
    "ranking_score": 0.12,
    "has_clash": False,
    "chain_plddt": [0.837, 0.8],
    "chain_ptm": [0.6, 0.5],
    "chain_pair_iptm": [[0.6, 0.1], [0.1, 0.5]],
}


def test_nucleo_rejects_chain_modifications():
    """Modified residues are not forwarded to Nucleo, so they are refused at input validation."""
    modified = Chain(
        sequence="GGGUAACCC", entity_type="rna", modifications=[ChainModification(position=4, modification_code="PSU")]
    )
    with pytest.raises(ValueError, match="does not allow chain modifications"):
        NucleoInput(complexes=[Complex(chains=[modified])])


def test_nucleo_local_checkpoint_is_rejected_on_remote_workers():
    """Remote workers cannot read an arbitrary checkpoint from the caller's filesystem."""
    assert NucleoConfig().remote_unsupported_reason("modal") is None
    assert NucleoConfig(model_checkpoint="/local/custom.pt").remote_unsupported_reason("modal")


def test_nucleo_setup_fetches_every_bundled_checkpoint():
    """Every bundled checkpoint name the runner resolves must be downloaded by setup.sh."""
    from proto_tools.tools.structure_prediction.nucleo.nucleo_prediction import _BUNDLED_CHECKPOINTS

    setup = (_TOOLKIT_DIR / "standalone/setup.sh").read_text()
    for name in _BUNDLED_CHECKPOINTS:
        assert f"{name}.pt" in setup, f"setup.sh does not download bundled checkpoint {name}"


def test_nucleo_seed_replaces_seed_list(monkeypatch):
    """``config.seed`` overrides ``seeds``; RNA chain positions are sent per complex."""
    captured = []

    def dispatch(_toolkit, payload, **_kwargs):
        captured.append(payload)
        return {
            "results": [
                {
                    "structure_cif_output": synthetic_cif(["A", "B"]),
                    "metrics": {"avg_plddt": 0.8, "ptm": 0.7, "iptm": 0.1, "gpde": 1.0, "ranking_score": 0.2},
                    "seed": 7,
                    "sample_index": 0,
                }
            ]
        }

    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.nucleo.nucleo_prediction.ToolInstance.dispatch", dispatch
    )
    complex_ = Complex(
        chains=[Chain(id="A", sequence="MKV", entity_type="protein"), Chain(id="B", sequence="GGA", entity_type="rna")]
    )
    run_nucleo_prediction(NucleoInput(complexes=[complex_]), NucleoConfig(use_msa=False, seed=7, seeds=[1, 2]))
    assert captured[0]["seeds"] == [7]
    assert captured[0]["rna_chain_positions"] == [[1]]


@pytest.fixture
def standalone_module(monkeypatch):
    """Load the isolated runner with the same shared helpers used by real workers."""
    pytest.importorskip("gemmi")
    from proto_tools.utils.standalone_helpers_source import standalone_helpers

    monkeypatch.setitem(sys.modules, "standalone_helpers", standalone_helpers)
    spec = importlib.util.spec_from_file_location("_nucleo_standalone_test", _TOOLKIT_DIR / "standalone/inference.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_upstream_outputs(root: Path, n_tokens: int = 2) -> np.ndarray:
    """Write the files predict_with_chemmap.py leaves for one job: seed 101, samples 0-1, pick sample 1."""
    job = root / "job"
    predictions = job / "seed_101" / "predictions"
    predictions.mkdir(parents=True)
    (job / "top_1_by_plddt").mkdir()
    (job / "top_1_by_plddt" / "manifest.tsv").write_text("rank\tseed\tsample_idx\n1\t101\t1\n")
    for sample in (0, 1):
        (predictions / f"job_seed_101_sample_{sample}.cif").write_text(synthetic_cif(["A", "B"]))
        (predictions / f"job_seed_101_summary_confidence_sample_{sample}.json").write_text(json.dumps(_SUMMARY))
        pae = [[float(sample)] * n_tokens for _ in range(n_tokens)]
        (predictions / f"job_full_data_sample_{sample}.json").write_text(json.dumps({"token_pair_pae": pae}))
    profile = np.random.default_rng(0).random((2, 2, 10))
    np.savez(predictions / "job_seed_101_chemmap.npz", profile_1D=profile)
    return profile


@pytest.mark.parametrize("include_pae", [False, True])
def test_nucleo_standalone_reads_the_ranked_sample(standalone_module, tmp_path, include_pae):
    """The manifest's pick supplies the structure, rescaled pLDDT, PAE and that sample's reactivity."""
    profile = _write_upstream_outputs(tmp_path)
    out = standalone_module.NucleoModel._extract_job(tmp_path, "job", "plddt", [1], include_pae)
    assert (out["seed"], out["sample_index"]) == (101, 1)
    metrics = out["metrics"]
    assert metrics["avg_plddt"] == pytest.approx(0.837)
    assert metrics["ptm_rna"] == pytest.approx(0.58)
    assert metrics["avg_pae"] == pytest.approx(1.0)
    assert ("pae" in metrics) == include_pae
    # Chain B is token 1; DMS is channel 0 and 2A3 channel 1.
    assert metrics["reactivity_dms"] == [[pytest.approx(profile[1, 1, 0])]]
    assert metrics["reactivity_2a3"] == [[pytest.approx(profile[1, 1, 1])]]


def test_nucleo_standalone_omits_rna_metrics_without_rna(standalone_module, tmp_path):
    """Complexes without RNA chains carry no RNA pTM or reactivity."""
    _write_upstream_outputs(tmp_path)
    metrics = standalone_module.NucleoModel._extract_job(tmp_path, "job", "plddt", [], False)["metrics"]
    assert not {"ptm_rna", "reactivity_dms", "reactivity_2a3"} & metrics.keys()


def test_nucleo_standalone_rejects_token_count_mismatch(standalone_module, tmp_path):
    """A PAE matrix that does not match the structure's tokens fails instead of misaligning reactivity."""
    _write_upstream_outputs(tmp_path, n_tokens=3)
    with pytest.raises(RuntimeError, match="tokens"):
        standalone_module.NucleoModel._extract_job(tmp_path, "job", "plddt", [1], False)


def _assert_rna_prediction(result, length: int) -> None:
    assert result.success
    assert result.tool_id == "nucleo-prediction"
    assert len(result.structures) == 1
    structure = result.structures[0]
    assert is_valid_structure(structure.structure_cif)
    metrics = structure.metrics
    for key in ("reactivity_dms", "reactivity_2a3"):
        assert len(metrics[key]) == 1 and len(metrics[key][0]) == length
        assert all(0.0 <= value <= 1.0 for value in metrics[key][0])
    assert 0.0 <= metrics["ptm_rna"] <= 1.0
    assert_metrics_in_spec(result)


@pytest.mark.uses_gpu
def test_nucleo_prediction_example_input():
    """Fold the 73-nt quickstart RNA with one diffusion sample and return per-nucleotide reactivity."""
    from proto_tools.tools.structure_prediction.nucleo.nucleo_prediction import example_input

    result = run_nucleo_prediction(example_input(), NucleoConfig.minimal(seed=101))
    _assert_rna_prediction(result, len(_RNA))
    plddt = result.structures[0].per_residue_plddt
    assert plddt is not None and len(plddt) == len(_RNA)


@pytest.mark.benchmark("nucleo-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_nucleo_prediction_benchmark(request):
    """Benchmark the quickstart RNA at default sampling on cold and warm workers."""
    from tests.conftest import benchmark_twice

    inputs = NucleoInput(complexes=[_RNA])
    config = NucleoConfig(verbose=True)
    result = benchmark_twice(request, "nucleo", lambda: run_nucleo_prediction(inputs, config))
    _assert_rna_prediction(result, len(_RNA))
