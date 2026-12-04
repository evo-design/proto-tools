"""Tests for the ChromBPNet toolkit (ChromBPNet accessibility and BPNet TF ChIP-seq)."""

import random
import re
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from tests.conftest import benchmark_twice, random_dna_sequences
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

_HS2_FASTA = Path(__file__).parent.parent / "dummy_data" / "hbb_lcr_hs2_hg38.fna"
_K562_DNASE = "encode-chrombpnet-DNASE-K562-ENCSR000EOT-ENCSR296UHQ"
_K562_CTCF = "encode-bpnet-CTCF-ChIP-seq-K562-ENCSR000EGM-ENCSR957ZSR"


def _hs2() -> str:
    """The 2,114 bp hg38 window centered on the beta-globin LCR HS2 cCRE."""
    return "".join(line.strip() for line in _HS2_FASTA.read_text().splitlines()[1:])


def _shuffles(sequence: str, n: int) -> list[str]:
    rng = random.Random(0)
    return ["".join(rng.sample(sequence, len(sequence))) for _ in range(n)]


def _fake_applied(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"fold": spec["fold"], "file": spec.get("path") or spec["filename"], "sha256": "0" * 64}
        for spec in payload["checkpoints"]
    ]


def _model_dir(root: Path, folds: list[int], name: str) -> Path:
    """Create an empty local model directory with the kundajelab repository layout."""
    for fold in folds:
        (root / f"fold_{fold}").mkdir(parents=True)
        (root / f"fold_{fold}" / name.format(fold=fold)).write_bytes(b"")
    return root


# ── Catalog ───────────────────────────────────────────────────────────────────


@pytest.mark.parametrize(("collection", "rows"), [("chrombpnet", 1512), ("bpnet", 2339)])
def test_chrombpnet_catalog_bundles_every_encode_model(collection: str, rows: int) -> None:
    """Each bundled catalog lists every ENCODE model of its collection, pinned to one commit."""
    from proto_tools.tools.sequence_scoring.chrombpnet import CHROMBPNET_COLLECTIONS, load_catalog

    catalog = load_catalog(collection)
    spec = CHROMBPNET_COLLECTIONS[collection]

    assert len(catalog) == rows
    assert spec.default_model in catalog
    assert all(re.fullmatch(r"[0-9a-f]{40}", entry.revision) for entry in catalog.values())
    assert all(name.startswith(spec.repo_prefix) for name in catalog)


def test_chrombpnet_config_resolves_names_and_accessions() -> None:
    """A model is named by repository (with or without the org) or by either ENCODE accession."""
    from proto_tools.tools.sequence_scoring.chrombpnet import ChromBPNetAccessibilityConfig, ChromBPNetBPNetConfig
    from proto_tools.tools.sequence_scoring.chrombpnet.catalog import catalog_entry

    for name in (_K562_DNASE, f"kundajelab/{_K562_DNASE}", "ENCSR000EOT", "ENCSR296UHQ"):
        entry = catalog_entry(ChromBPNetAccessibilityConfig(model_checkpoint=name).model_checkpoint, "chrombpnet")
        assert entry is not None and entry.repo == _K562_DNASE
        assert entry.assay == "DNase-seq" and entry.biosample == "K562"
    entry = catalog_entry(ChromBPNetBPNetConfig(model_checkpoint="ENCSR000EGM").model_checkpoint, "bpnet")
    assert entry is not None and entry.repo == _K562_CTCF and entry.target == "CTCF"


def test_chrombpnet_config_rejects_wrong_collection_and_suggests_names() -> None:
    """A model of the other collection, a typo or an unknown accession is an error with a hint."""
    from proto_tools.tools.sequence_scoring.chrombpnet import ChromBPNetAccessibilityConfig, ChromBPNetBPNetConfig

    with pytest.raises(ValidationError, match="run it with the BPNet tool"):
        ChromBPNetAccessibilityConfig(model_checkpoint=_K562_CTCF)
    with pytest.raises(ValidationError, match="run it with the ChromBPNet tool"):
        ChromBPNetBPNetConfig(model_checkpoint=_K562_DNASE)
    with pytest.raises(ValidationError, match=f"did you mean {_K562_DNASE}"):
        ChromBPNetAccessibilityConfig(model_checkpoint=_K562_DNASE.replace("K562", "K526"))
    with pytest.raises(ValidationError, match=r"no bpnet model .*ENCSR000EOT"):
        ChromBPNetBPNetConfig(model_checkpoint="ENCSR000EOT")


def test_chrombpnet_config_local_models_are_local_only(tmp_path: Path) -> None:
    """A local directory or .h5 resolves to an absolute path and is refused on remote devices."""
    from proto_tools.tools.sequence_scoring.chrombpnet import ChromBPNetAccessibilityConfig

    model_dir = _model_dir(tmp_path / "m", [0], "model.chrombpnet_nobias.fold_{fold}.ENCSR000AAA.h5")
    config = ChromBPNetAccessibilityConfig(model_checkpoint=str(model_dir))

    assert config.model_checkpoint == str(model_dir.resolve())
    assert "local path" in (config.remote_unsupported_reason("modal") or "")
    assert ChromBPNetAccessibilityConfig().remote_unsupported_reason("modal") is None
    with pytest.raises(ValidationError, match="neither a model name"):
        ChromBPNetAccessibilityConfig(model_checkpoint=str(tmp_path / "missing"))
    (tmp_path / "weights.pt").write_bytes(b"")
    with pytest.raises(ValidationError, match=r"not a Keras \.h5"):
        ChromBPNetAccessibilityConfig(model_checkpoint=str(tmp_path / "weights.pt"))


def test_chrombpnet_checkpoint_specs_expand_folds(tmp_path: Path) -> None:
    """A catalog model expands to one pinned file per fold; a local directory to its fold files."""
    from proto_tools.tools.sequence_scoring.chrombpnet import ChromBPNetAccessibilityConfig, ChromBPNetBPNetConfig
    from proto_tools.tools.sequence_scoring.chrombpnet.shared_data_models import checkpoint_specs

    specs, info = checkpoint_specs(ChromBPNetAccessibilityConfig(folds=[0, 3]), "chrombpnet_nobias")
    assert [spec["fold"] for spec in specs] == [0, 3]
    assert specs[1]["repo_id"] == f"kundajelab/{_K562_DNASE}"
    assert specs[1]["filename"] == "fold_3/model.chrombpnet_nobias.fold_3.ENCSR000EOT.h5"
    assert info.revision == specs[1]["revision"] and info.folds == [0, 3]

    bpnet_dir = _model_dir(tmp_path / "bp", [0, 1], "model.h5")
    specs, info = checkpoint_specs(ChromBPNetBPNetConfig(model_checkpoint=str(bpnet_dir), folds=[1]), "bpnet")
    assert specs == [{"fold": 1, "path": str(bpnet_dir.resolve() / "fold_1" / "model.h5")}]
    assert info.revision is None

    with pytest.raises(ValueError, match=r"expected one fold_2/model\.h5"):
        checkpoint_specs(ChromBPNetBPNetConfig(model_checkpoint=str(bpnet_dir), folds=[2]), "bpnet")
    single = bpnet_dir / "fold_0" / "model.h5"
    specs, info = checkpoint_specs(ChromBPNetBPNetConfig(model_checkpoint=str(single)), "bpnet")
    assert specs == [{"fold": None, "path": str(single.resolve())}] and info.folds == []


def test_chrombpnet_padding_places_the_core() -> None:
    """Short sequences are centered in Ns or tiled, and the core maps into the 1,000 bp output."""
    from proto_tools.tools.sequence_scoring.chrombpnet.shared_data_models import model_window

    window, start, end = model_window("ACGT" * 64, "n")
    assert len(window) == 2114 and window[929:1185] == "ACGT" * 64 and set(window[:929]) == {"N"}
    assert (start, end) == (372, 628)
    window, start, end = model_window("ACGT" * 64, "repeat")
    assert window == ("ACGT" * 64 * 9)[:2114] and (start, end) == (372, 628)
    assert model_window("A" * 2114, "none")[1:] == (0, 1000)
    with pytest.raises(ValueError, match="set padding='n' or padding='repeat'"):
        model_window("ACGT", "none")


def test_chrombpnet_input_rejects_long_sequences() -> None:
    """The models read 2,114 bp; a longer sequence is rejected rather than cropped."""
    from proto_tools.tools.sequence_scoring.chrombpnet import ChromBPNetAccessibilityInput

    assert ChromBPNetAccessibilityInput(sequences="acgt").sequences == ["ACGT"]
    with pytest.raises(ValidationError, match="at most 2114 bp"):
        ChromBPNetAccessibilityInput(sequences=["A" * 2115])


# ── Wrappers (dispatch mocked) ────────────────────────────────────────────────


def test_chrombpnet_accessibility_maps_worker_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """run_chrombpnet_accessibility sends padded windows and cores, and maps rows and provenance."""
    import proto_tools.tools.sequence_scoring.chrombpnet.chrombpnet_accessibility as module
    from proto_tools.tools import (
        ChromBPNetAccessibilityConfig,
        ChromBPNetAccessibilityInput,
        run_chrombpnet_accessibility,
    )

    payloads = []

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        payloads.append((toolkit, payload))
        row = {"log_counts": 2.0, "fold_log_counts": [1.5, 2.5], "counts": 6.5, "core_counts": 3.0}
        return {"scores": [{**row, "profile": [[0.001] * 1000]}], "applied": _fake_applied(payload)}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    result = run_chrombpnet_accessibility(
        ChromBPNetAccessibilityInput(sequences=["ACGT" * 64]),
        ChromBPNetAccessibilityConfig(folds=[0, 4], padding="n", return_profile=True, model_variant="bias_scaled"),
    )

    toolkit, payload = payloads[0]
    assert toolkit == "chrombpnet" and payload["operation"] == "accessibility"
    assert payload["cores"] == [(372, 628)] and len(payload["sequences"][0]) == 2114
    assert payload["checkpoints"][1]["filename"] == "fold_4/model.bias_scaled.fold_4.ENCSR000EOT.h5"
    first = result.results[0]
    assert first.scores["core_counts"] == 3.0 and first.scores.fold_log_counts == [1.5, 2.5]
    assert (first.core_start, first.core_end) == (372, 628) and len(first.profile or []) == 1000
    assert result.model.variant == "bias_scaled" and result.model.folds == [0, 4]
    assert len(result.model.checkpoint_sha256) == 2
    assert_metrics_in_spec(result)


def test_chrombpnet_bpnet_refuses_mismatched_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """A worker that ran other folds than requested raises instead of mislabeling the output."""
    import proto_tools.tools.sequence_scoring.chrombpnet.chrombpnet_bpnet as module
    from proto_tools.tools import ChromBPNetBPNetConfig, ChromBPNetBPNetInput, run_chrombpnet_bpnet

    def fake_dispatch(toolkit, payload, *, instance=None, config=None):
        row = {"log_counts": 2.0, "fold_log_counts": [2.0], "counts": 6.4, "core_counts": 6.4}
        return {"scores": [row], "applied": _fake_applied(payload)[:1]}

    monkeypatch.setattr(module.ToolInstance, "dispatch", staticmethod(fake_dispatch))
    with pytest.raises(RuntimeError, match=r"ran folds \[0\] but \[0, 1\] were requested"):
        run_chrombpnet_bpnet(ChromBPNetBPNetInput(sequences=["A" * 2114]), ChromBPNetBPNetConfig(folds=[0, 1]))


# ── Integration ───────────────────────────────────────────────────────────────


@pytest.mark.uses_env
@pytest.mark.parametrize("tool_key", ["chrombpnet-accessibility", "chrombpnet-bpnet"])
def test_chrombpnet_example_input_on_cpu(tool_key: str) -> None:
    """Each tool runs its example input at the default model and folds on the CPU."""
    from proto_tools.tools.tool_registry import ToolRegistry

    spec = ToolRegistry.get(tool_key)
    assert spec.example_input is not None
    result = spec.function(spec.example_input(), spec.config_model(device="cpu"))

    assert result.success, result.error_message
    assert result.tool_id == tool_key
    validate_output(result)
    assert_metrics_in_spec(result)
    scores = result.results[0].scores
    assert len(scores.fold_log_counts) == 5
    assert scores["core_counts"] == pytest.approx(scores["counts"], rel=1e-6)


@pytest.mark.uses_env
def test_chrombpnet_accessibility_hs2_on_cpu() -> None:
    """K562 DNase predicts more accessibility at the HS2 enhancer than at shuffled copies."""
    from proto_tools.tools import (
        ChromBPNetAccessibilityConfig,
        ChromBPNetAccessibilityInput,
        run_chrombpnet_accessibility,
    )

    hs2 = _hs2()
    result = run_chrombpnet_accessibility(
        ChromBPNetAccessibilityInput(sequences=[hs2, *_shuffles(hs2, 4)]),
        ChromBPNetAccessibilityConfig(device="cpu", return_profile=True),
    )

    assert result.success, result.error_message
    values = [r.scores["log_counts"] for r in result.results]
    assert values[0] > max(values[1:])
    assert sum(result.results[0].profile or []) == pytest.approx(1.0, abs=1e-5)
    assert len(result.model.checkpoint_sha256[0]) == 64


@pytest.mark.uses_env
def test_chrombpnet_bpnet_stranded_profile_on_cpu() -> None:
    """BPNet loads despite its Python 3.7 Lambda and returns a joint two-strand profile."""
    from proto_tools.tools import ChromBPNetBPNetConfig, ChromBPNetBPNetInput, run_chrombpnet_bpnet

    result = run_chrombpnet_bpnet(
        ChromBPNetBPNetInput(sequences=["ACGT" * 64]),
        ChromBPNetBPNetConfig(device="cpu", padding="n", folds=[0, 1], return_profile=True),
    )

    assert result.success, result.error_message
    first = result.results[0]
    profile = first.profile or []
    assert [len(strand) for strand in profile] == [1000, 1000]
    assert sum(map(sum, profile)) == pytest.approx(1.0, abs=1e-5)
    assert first.scores["core_counts"] < first.scores["counts"]


# ── Benchmarks ────────────────────────────────────────────────────────────────


@pytest.mark.benchmark("chrombpnet-accessibility")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_chrombpnet_accessibility_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark chrombpnet-accessibility on 2,000 windows of 2,114 bp, five folds (cold + warm)."""
    from proto_tools.tools import (
        ChromBPNetAccessibilityConfig,
        ChromBPNetAccessibilityInput,
        run_chrombpnet_accessibility,
    )

    inputs = ChromBPNetAccessibilityInput(sequences=random_dna_sequences(n=2000, length=2114, seed=0))
    config = ChromBPNetAccessibilityConfig()

    result = benchmark_twice(request, "chrombpnet", lambda: run_chrombpnet_accessibility(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "chrombpnet-accessibility" and len(result.results) == 2000


@pytest.mark.benchmark("chrombpnet-bpnet")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_chrombpnet_bpnet_benchmark(request: pytest.FixtureRequest) -> None:
    """Benchmark chrombpnet-bpnet on 2,000 windows of 2,114 bp, five folds (cold + warm)."""
    from proto_tools.tools import ChromBPNetBPNetConfig, ChromBPNetBPNetInput, run_chrombpnet_bpnet

    inputs = ChromBPNetBPNetInput(sequences=random_dna_sequences(n=2000, length=2114, seed=0))
    config = ChromBPNetBPNetConfig()

    result = benchmark_twice(request, "chrombpnet", lambda: run_chrombpnet_bpnet(inputs, config))
    validate_output(result)
    assert_metrics_in_spec(result)
    assert result.tool_id == "chrombpnet-bpnet" and len(result.results) == 2000
