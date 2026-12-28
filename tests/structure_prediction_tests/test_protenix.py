"""tests/structure_prediction_tests/test_protenix.py.

Tests for Protenix.
"""

import importlib.util
import json
import threading
from pathlib import Path

import pytest
from pydantic import ValidationError

from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.structure_prediction import (
    Chain,
    Complex,
    ProtenixConfig,
    ProtenixInput,
    run_protenix,
)
from proto_tools.tools.structure_prediction.protenix.protenix import (
    _PROTENIX_V2_MAX_TOKENS,
    protenix_seeds,
)
from proto_tools.utils import ToolInstance
from tests._structure_fixtures import synthetic_cif
from tests.conftest import benchmark_twice, make_persistent_fixture
from tests.structure_prediction_tests._fasta_helpers import load_benchmark_complex
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec

_persistent_tool = make_persistent_fixture("protenix")

# Cro repressor from bacteriophage lambda. Short, well-folded test protein.
_CRO_SEQUENCE = "MQTQNNSREKQAAALERLFLSCFLKDPVPKPLQEGTCDDVLCRELLNESETHLVQSIFRKESKVPGA"

# One checkpoint per architecture family (base, constraint, mini-ESM, tiny).
_PROTENIX_MODEL_VARIANTS = [
    "protenix_base_default_v1.0.0",
    "protenix_base_constraint_v0.5.0",
    "protenix_mini_esm_v0.5.0",
    "protenix_tiny_default_v0.5.0",
]


# ── Validation tests (no GPU required) ──────────────────────────────────────


def test_protenix_config_rejects_invalid_model_name():
    with pytest.raises(ValidationError, match="model_name"):
        ProtenixConfig(model_name="protenix_nonexistent_v99.0.0")


@pytest.mark.parametrize(
    "model_name, expected_cycles, expected_steps",
    [
        ("protenix_base_default_v1.0.0", 10, 200),
        ("protenix_mini_default_v0.5.0", 4, 5),
        ("protenix_tiny_default_v0.5.0", 4, 5),
        ("protenix-v2", 10, 200),
    ],
)
def test_protenix_config_schedule_defaults_per_variant(model_name, expected_cycles, expected_steps):
    """Unset cycles/steps resolve to the upstream native schedule per variant."""
    config = ProtenixConfig(model_name=model_name)
    assert config.num_pairformer_cycles == expected_cycles
    assert config.num_diffusion_steps == expected_steps


def test_protenix_config_explicit_schedule_overrides_variant_default():
    """User-supplied cycles/steps win over the per-variant default."""
    config = ProtenixConfig(
        model_name="protenix_mini_default_v0.5.0",
        num_pairformer_cycles=8,
        num_diffusion_steps=100,
    )
    assert config.num_pairformer_cycles == 8
    assert config.num_diffusion_steps == 100


def test_protenix_unpaired_msa_path_gets_deep_per_chain_unpaired(tmp_path):
    """The unpaired slot receives each chain's deep unpaired MSA; the paired slot the shallow paired set."""
    from pathlib import Path

    from proto_tools.entities.msa import MSA
    from proto_tools.tools.structure_prediction.protenix.protenix import _write_msas_to_batch_json
    from proto_tools.tools.structure_prediction.shared_data_models import ComplexMSAs

    seq_a, seq_b = "MKTAYIAKQR", "GSHMEELLSK"
    cx = Complex(chains=[Chain(sequence=seq_a, entity_type="protein"), Chain(sequence=seq_b, entity_type="protein")])
    paired = {i: MSA(aligned_sequences=[s, s]) for i, s in enumerate([seq_a, seq_b])}  # 2 rows
    unpaired = {i: MSA(aligned_sequences=[s, s, s, s, s]) for i, s in enumerate([seq_a, seq_b])}  # 5 rows
    inputs = ProtenixInput(
        complexes=[cx], msas=[ComplexMSAs(per_chain=paired, paired=True, unpaired_per_chain=unpaired)]
    )
    batch_json = [{"sequences": [{"proteinChain": {}}, {"proteinChain": {}}]}]

    _write_msas_to_batch_json(batch_json, inputs, ProtenixConfig(), str(tmp_path))

    for entry in batch_json[0]["sequences"]:
        pc = entry["proteinChain"]
        unpaired_rows = Path(pc["unpairedMsaPath"]).read_text().count(">")
        paired_rows = Path(pc["pairedMsaPath"]).read_text().count(">")
        assert unpaired_rows == 5, f"unpairedMsaPath should carry the deep unpaired, got {unpaired_rows}"
        assert paired_rows == 2, f"pairedMsaPath should carry the paired set, got {paired_rows}"


def test_protenix_partial_supplied_bundle_gives_every_chain_an_msa_path(tmp_path):
    """A chain without a path makes Protenix search its own server and overwrite the supplied MSAs."""
    from proto_tools.entities.msa import MSA
    from proto_tools.tools.structure_prediction.protenix.protenix import _write_msas_to_batch_json
    from proto_tools.tools.structure_prediction.shared_data_models import ComplexMSAs

    target, binder, linker = "MKTAYIAKQR", "GSHMLEDPVD", "ACDEFGHIKL"
    inputs = ProtenixInput(
        complexes=[Complex(chains=[Chain(sequence=s, entity_type="protein") for s in (target, binder, linker)])],
        msas=[
            ComplexMSAs(
                per_chain={0: MSA(aligned_sequences=[target, "MKTAYIAKQA", "MKTAYIAKQE"])},
                unpaired_per_chain={2: MSA(aligned_sequences=[linker, "ACDEFGHIKA"])},
            )
        ],
    )
    batch_json = [{"sequences": [{"proteinChain": {}} for _ in range(3)]}]

    _write_msas_to_batch_json(batch_json, inputs, ProtenixConfig(), str(tmp_path))

    paths = [entry["proteinChain"]["unpairedMsaPath"] for entry in batch_json[0]["sequences"]]
    assert [Path(path).read_text().count(">") for path in paths] == [3, 1, 2]
    assert Path(paths[1]).read_text() == f">query\n{binder}\n"


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_protenix_does_not_search_for_a_partial_supplied_bundle(tmp_path):
    """Protenix's own need_msa_search stays False on the JSON we write for a target-only MSA."""
    from proto_tools.entities.msa import MSA
    from proto_tools.tools.structure_prediction.protenix.protenix import _write_msas_to_batch_json
    from proto_tools.tools.structure_prediction.shared_data_models import ComplexMSAs
    from proto_tools.utils import run_in_env

    target, binder = "MKTAYIAKQR", "GSHMLEDPVD"
    inputs = ProtenixInput(
        complexes=[
            Complex(
                chains=[Chain(sequence=target, entity_type="protein"), Chain(sequence=binder, entity_type="protein")]
            )
        ],
        msas=[ComplexMSAs(per_chain={0: MSA(aligned_sequences=[target, "MKTAYIAKQA"])})],
    )
    batch_json = [{"sequences": [{"proteinChain": {"sequence": target}}, {"proteinChain": {"sequence": binder}}]}]
    _write_msas_to_batch_json(batch_json, inputs, ProtenixConfig(), str(tmp_path))
    job_path = tmp_path / "job.json"
    job_path.write_text(json.dumps(batch_json[0]))

    code = "import json, sys\nfrom runner.msa_search import need_msa_search\nprint(need_msa_search(json.load(open(sys.argv[1]))))"
    assert run_in_env("protenix", code=code, args=[str(job_path)], timeout=1800).strip().splitlines()[-1] == "False"


# ── protenix-v2 token limit (no GPU) ─────────────────────────────────────────


@pytest.mark.parametrize(
    ("model_name", "n_residues", "rejected"),
    [
        ("protenix-v2", _PROTENIX_V2_MAX_TOKENS + 1, True),  # over the cap
        ("protenix-v2", _PROTENIX_V2_MAX_TOKENS, False),  # boundary is inclusive
        ("protenix_base_default_v1.0.0", _PROTENIX_V2_MAX_TOKENS + 1, False),  # other models are uncapped
    ],
)
def test_protenix_v2_token_limit(model_name, n_residues, rejected):
    """Only protenix-v2 enforces the 2,560-token cap; the boundary is inclusive.

    An explicit ``model_name="protenix-v2"`` is refused universally by ``invalid_input_reason``
    before backend resolution or MSA search.
    """
    inputs = ProtenixInput(complexes=[Complex(chains=[Chain(sequence="A" * n_residues, entity_type="protein")])])
    reason = ProtenixConfig(model_name=model_name).invalid_input_reason(inputs)
    assert (reason is not None) is rejected
    if rejected:
        assert "exceeding the protenix-v2" in reason


def test_protenix_v2_token_limit_refuses_before_preprocess_and_msa_search(monkeypatch):
    """End-to-end: oversized complexes fail before preprocess/MSA search on both explicit v2 and colabfold default."""
    import dataclasses

    import proto_tools.backends as backends
    from proto_tools.backends import BackendUnavailableError, IncompatibleInputError
    from proto_tools.backends.colabfold import COLABFOLD
    from tests._gpu_mocks import install_fake_gpus

    oversized = ProtenixInput(
        complexes=[Complex(chains=[Chain(sequence="A" * (_PROTENIX_V2_MAX_TOKENS + 1), entity_type="protein")])]
    )
    monkeypatch.setattr(
        ProtenixConfig,
        "preprocess",
        lambda *a, **k: pytest.fail("preprocess / MSA search must not run for an oversized complex"),
    )
    monkeypatch.setattr(
        "proto_tools.tools.structure_prediction.protenix.protenix.ToolInstance.dispatch",
        lambda *a, **k: pytest.fail("worker dispatch must not run for an oversized complex"),
    )

    # 1. Explicit model_name="protenix-v2" fails universally in invalid_input_reason with plain ValueError.
    with pytest.raises(ValueError, match="exceeding the protenix-v2") as exc:
        run_protenix(oversized, ProtenixConfig(model_name="protenix-v2", device="cpu", use_msa=True))
    assert not isinstance(exc.value, BackendUnavailableError)

    # 2. Unset model_name on colabfold resolves via PerBackend default to protenix-v2 and raises
    # IncompatibleInputError (not masked by cpu_fallback into IncompatibleDeviceError).
    install_fake_gpus(monkeypatch, 1)
    spec = backends.get_backend(COLABFOLD)
    monkeypatch.setitem(backends._BACKENDS, COLABFOLD, dataclasses.replace(spec, hardware_reason=lambda _device: None))
    with pytest.raises(IncompatibleInputError, match="exceeding the protenix-v2"):
        run_protenix(oversized, ProtenixConfig(backend="colabfold", use_msa=True))


def test_the_token_cap_follows_the_backend_asked_about_not_the_configs_own():
    """The hook answers for the backend it is given, however the config was built.

    Resolution hands it a config already holding the backend's ``PerBackend`` defaults, but a
    direct call does not, so reading ``model_name`` off the config answers for the wrong backend:
    a bare config misses ``colabfold``'s cap, and a colabfold config imposes it on ``reference``.
    """
    from proto_tools.backends import REFERENCE
    from proto_tools.backends.colabfold import COLABFOLD

    oversized = ProtenixInput(
        complexes=[Complex(chains=[Chain(sequence="A" * (_PROTENIX_V2_MAX_TOKENS + 1), entity_type="protein")])]
    )

    reason = ProtenixConfig().incompatible_input_reason(oversized, COLABFOLD, "cuda")
    assert reason is not None and "exceeding the protenix-v2" in reason
    assert f"backend {COLABFOLD!r} defaults" in reason

    assert ProtenixConfig(backend=COLABFOLD).incompatible_input_reason(oversized, REFERENCE, "cuda") is None


def test_an_oversized_complex_falls_through_colabfold_to_a_backend_without_the_cap(monkeypatch):
    """With no backend named, a complex over the cap passes colabfold over and resolves to reference.

    The cap belongs to the model colabfold defaults to, not to the call, so resolution must try the
    next candidate rather than refuse outright, which is what an explicit backend would do.
    """
    import dataclasses

    import proto_tools.backends as backends
    from proto_tools.backends import REFERENCE
    from proto_tools.backends.colabfold import COLABFOLD
    from tests._gpu_mocks import install_fake_gpus

    oversized = ProtenixInput(
        complexes=[Complex(chains=[Chain(sequence="A" * (_PROTENIX_V2_MAX_TOKENS + 1), entity_type="protein")])]
    )
    install_fake_gpus(monkeypatch, 1)
    spec = backends.get_backend(COLABFOLD)
    monkeypatch.setitem(
        backends._BACKENDS,
        COLABFOLD,
        dataclasses.replace(
            spec, hardware_reason=lambda _device: None, preferred_on=spec.preferred_on | {backends.platform_key()}
        ),
    )

    execution = ProtenixConfig(use_msa=False).resolve_execution("gpu", cpu_fallback=False, inputs=oversized)
    assert execution.backend == REFERENCE

    within_cap = ProtenixInput(complexes=[Complex(chains=[Chain(sequence="A" * 16, entity_type="protein")])])
    assert ProtenixConfig(use_msa=False).resolve_execution("gpu", cpu_fallback=False, inputs=within_cap).backend == (
        COLABFOLD
    )


# ── Seeds ───────────────────────────────────────────────────────────────────


def test_seeded_complexes_take_consecutive_seeds():
    assert protenix_seeds(ProtenixConfig(seed=9), 3) == [[9], [10], [11]]


def test_unseeded_complexes_draw_one_fresh_seed_per_entry(monkeypatch):
    """The listed values are ignored; each complex shifts the draw by its index times the count."""
    draws = iter([100, 200])
    monkeypatch.setattr(ProtenixConfig, "get_random_int", staticmethod(lambda: next(draws)))
    assert protenix_seeds(ProtenixConfig(seeds=[4, 5]), 2) == [[100, 200], [102, 202]]


def test_reference_runs_each_complex_with_its_own_seeds(monkeypatch):
    """Protenix takes one seed list per run, so each complex is a run of its own."""
    calls: list[dict] = []

    def fake_dispatch(toolkit, input_data, **kwargs):
        calls.append({**input_data, "jobs": json.loads(Path(input_data["input_json_path"]).read_text())})
        return {"results": [{"structure_cif_output": synthetic_cif(["A"]), "metrics": {}}]}

    monkeypatch.setattr("proto_tools.tools.structure_prediction.protenix.protenix.ToolInstance.dispatch", fake_dispatch)
    complex_ = Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein")])
    config = ProtenixConfig(backend="reference", device="cpu", use_msa=False, seed=9)
    result = run_protenix(ProtenixInput(complexes=[complex_, complex_]), config)
    assert result.success, result.errors
    assert [call["seeds"] for call in calls] == ["9", "10"]
    assert [[job["name"] for job in call["jobs"]] for call in calls] == [["protenix_job_0"], ["protenix_job_1"]]


# ── Ligand JSON shape: CCD-prefer dispatch ─────────────────────────────────


def _protenix_ligand_entries(chains):
    """Build a Protenix JSON payload from ``chains`` and return its ligand entries."""
    inputs = ProtenixInput(complexes=[Complex(chains=chains)])
    payload = inputs.to_json(complex_idx=0, name="test")
    return [entry["ligand"] for entry in payload[0]["sequences"] if "ligand" in entry]


def test_protenix_ligand_uses_ccd_code_when_available():
    """Fragment with a resolved ccd_code serializes to ``CCD_<code>``, not raw SMILES."""
    from proto_tools.entities.ligands import Fragment

    atp = Fragment(ccd_code="ATP")
    assert atp.ccd_code == "ATP"  # invariant guard

    [ligand_entry] = _protenix_ligand_entries([Chain(sequence="MKTLPGCDA", entity_type="protein"), atp])
    assert ligand_entry == {"ligand": "CCD_ATP", "count": 1}


def test_protenix_ligand_falls_back_to_smiles_when_no_ccd_match():
    """Novel ligand (SMILES with no wwPDB CCD entry) serializes as raw SMILES."""
    from proto_tools.entities.ligands import Fragment

    # Synthetic perfluorinated terphenyl chain — not in the wwPDB CCD database.
    novel_smiles = "FC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)c1ccc(-c2ccc(-c3ccccc3)cc2)cc1"
    novel = Fragment(smiles=novel_smiles)
    assert novel.ccd_code is None  # invariant guard

    [ligand_entry] = _protenix_ligand_entries([Chain(sequence="MKTLPGCDA", entity_type="protein"), novel])
    assert ligand_entry == {"ligand": novel.smiles, "count": 1}


# ---------------------------------------------------------------------------
# GPU tests
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
@pytest.mark.slow
@pytest.mark.pins_backend("reference")
@pytest.mark.parametrize("model_name", _PROTENIX_MODEL_VARIANTS)
def test_protenix_model_variants(model_name):
    """Each Protenix model variant folds a simple protein and returns valid metrics."""
    complexes = [Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein")])]
    inputs = ProtenixInput(complexes=complexes)
    config = ProtenixConfig(
        model_name=model_name,
        use_msa=False,
        num_diffusion_samples=1,
        num_diffusion_steps=50,
        seeds=[42],
        verbose=True,
    )

    output = run_protenix(inputs, config)

    assert output.success
    assert len(output.structures) == 1

    structure = output.structures[0]
    assert structure.metrics is not None

    for metric in ("ptm", "iptm", "avg_plddt"):
        assert metric in structure.metrics, f"Missing {metric} for {model_name}"
        value = structure.metrics[metric]
        assert isinstance(value, (int, float)), f"{metric} should be numeric for {model_name}"
        assert 0.0 <= value <= 1.0, f"{metric}={value} out of range [0, 1] for {model_name}"

    if "gpde" in structure.metrics:
        assert isinstance(structure.metrics["gpde"], (int, float))


@pytest.mark.uses_gpu
@pytest.mark.slow
@pytest.mark.pins_backend("reference")
def test_protenix_mini_model_with_msa():
    """A mini model variant succeeds with MSA enabled."""
    complexes = [Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein")])]
    inputs = ProtenixInput(complexes=complexes)
    config = ProtenixConfig(
        model_name="protenix_mini_default_v0.5.0",
        use_msa=True,
        num_diffusion_samples=1,
        num_diffusion_steps=50,
        seeds=[42],
        verbose=True,
    )

    output = run_protenix(inputs, config)

    assert output.success
    assert len(output.structures) == 1
    assert output.structures[0].metrics["avg_plddt"] > 0.0


@pytest.mark.uses_gpu
@pytest.mark.slow
@pytest.mark.pins_backend("reference")
def test_protenix_holds_runner_across_calls():
    """Two calls inside persist_tool reuse the held InferenceRunner (no rebuild)."""
    complexes = [Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein")])]
    inputs = ProtenixInput(complexes=complexes)
    config = ProtenixConfig(
        model_name="protenix_tiny_default_v0.5.0",
        use_msa=False,
        num_diffusion_samples=1,
        num_diffusion_steps=20,
        seeds=[0],
        verbose=False,
    )

    introspect_payload = {
        "operation": "introspect_loaded",
        "model_name": config.model_name,
    }

    with ToolInstance.persist_tool("protenix"):
        run_protenix(inputs, config)
        info1 = ToolInstance.dispatch("protenix", introspect_payload, config=config)

        run_protenix(inputs, config)
        info2 = ToolInstance.dispatch("protenix", introspect_payload, config=config)

    assert info1["loaded"] and info2["loaded"]
    assert info1["runner_id"] is not None
    # Same Python object across calls — proves the runner wasn't rebuilt.
    assert info1["runner_id"] == info2["runner_id"]
    assert info1["cache_key"] == info2["cache_key"]


# ── PAE matrix surfacing ────────────────────────────────────────────────────


@pytest.mark.uses_gpu
@pytest.mark.pins_backend("reference")
def test_protenix_pae_surface():
    """avg_pae always emitted; pae square + self-consistent only when flag set."""
    complexes = [Complex(chains=[Chain(sequence=_CRO_SEQUENCE, entity_type="protein")])]
    inputs = ProtenixInput(complexes=complexes)
    base = {
        "model_name": "protenix_tiny_default_v0.5.0",
        "use_msa": False,
        "num_diffusion_samples": 1,
        "num_diffusion_steps": 20,
        "seeds": [0],
    }

    off = run_protenix(inputs, ProtenixConfig(**base))
    on = run_protenix(inputs, ProtenixConfig(**base, include_pae_matrix=True))

    off_m, on_m = off.structures[0].metrics, on.structures[0].metrics
    for m in (off_m, on_m):
        assert m["avg_pae"] is not None and m["avg_pae"] >= 0.0
    assert "pae" not in off_m.model_dump(exclude_none=True)

    pae = on_m["pae"]
    n = len(_CRO_SEQUENCE)
    assert pae is not None and len(pae) == n and all(len(row) == n for row in pae)
    # 2-decimal upstream rounding loosens the consistency tolerance vs Boltz2.
    expected = sum(sum(row) for row in pae) / (n * n)
    assert on_m["avg_pae"] == pytest.approx(expected, abs=1e-2)
    assert_metrics_in_spec(on)


# ── Benchmark ─────────────────────────────────────────────────────────────────


def test_protenix_input_accepts_string_shorthand():
    """Single-chain string input is normalised to a Complex."""
    inputs = ProtenixInput(complexes=["MKTL"])
    assert len(inputs.complexes) == 1
    assert inputs.complexes[0].chains[0].sequence == "MKTL"


@pytest.mark.benchmark("protenix-prediction")
@pytest.mark.slow
@pytest.mark.uses_gpu
def test_protenix_benchmark(request):
    """Benchmark protenix-prediction on the MfnG protein + L-tyrosine ligand with MSA (cold + warm).

    Single ~390-residue protein-ligand complex, run with the default base model. The MSA search is
    included because it is usually the dominant cost of a real fold, and because nothing else
    exercises that path. Cold pass measures weight load + first inference; warm pass measures
    inference only.
    """
    complex_ = load_benchmark_complex("MfnG_and_ligand")
    inputs = ProtenixInput(complexes=[complex_])
    config = ProtenixConfig(use_msa=True, verbose=True)

    result = benchmark_twice(request, "protenix", lambda: run_protenix(inputs=inputs, config=config))

    assert result.success, "Protenix benchmark run failed"
    assert len(result.structures) == 1
    assert is_valid_structure(result.structures[0].structure_cif)
    assert_metrics_in_spec(result)


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_protenix_reported_msa_depth_matches_data_config():
    from proto_tools.tools.structure_prediction.protenix.protenix import PROTENIX_MSA_MAX_ROWS
    from proto_tools.utils import run_in_env

    code = "from configs.configs_data import data_configs\nprint(data_configs['msa']['max_size']['test'])"
    assert int(run_in_env("protenix", code=code, timeout=1800).strip().splitlines()[-1]) == PROTENIX_MSA_MAX_ROWS


@pytest.fixture
def inference():
    """The reference worker module, loaded without its env (it imports torch only inside functions)."""
    path = ToolInstance._find_tool_dir("protenix") / "standalone" / "inference.py"
    spec = importlib.util.spec_from_file_location("_protenix_inference_for_tests", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("device", "kernel"), [("cuda:0", "cuequivariance"), ("cpu", "torch")])
def test_protenix_uses_the_cuequivariance_kernel_only_on_cuda(inference, monkeypatch, device, kernel):
    """A CPU call takes the torch path even in an env with cuequivariance, whose kernels are CUDA-only."""
    monkeypatch.setattr(inference, "_cuequivariance_available", lambda: True)
    assert inference._select_kernel(device) == kernel


def test_a_worker_never_removes_a_checkpoint_another_is_still_downloading(inference, monkeypatch, tmp_path):
    """Two workers share one checkpoint folder: the second waits for the first's download instead of deleting it."""
    monkeypatch.setattr(inference, "validate_checkpoint", lambda path: path.read_bytes() == b"complete")
    checkpoint = tmp_path / "protenix_base_constraint_v0.5.0.pt"
    downloading, second_entered = threading.Event(), threading.Event()

    def first_worker():
        with inference.checkpoints_ready(tmp_path):
            checkpoint.write_bytes(b"partial")
            downloading.set()
            second_entered.wait(timeout=1)
            checkpoint.write_bytes(b"complete")

    def second_worker():
        downloading.wait(timeout=5)
        with inference.checkpoints_ready(tmp_path):
            second_entered.set()

    workers = [threading.Thread(target=target, daemon=True) for target in (first_worker, second_worker)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=10)
    assert checkpoint.read_bytes() == b"complete"


@pytest.mark.uses_env
@pytest.mark.pins_backend("reference")
def test_protenix_selects_the_cuequivariance_kernel():
    """Protenix's env installs cuequivariance, so its kernel check must select it."""
    from proto_tools.utils import run_in_env

    check = Path(__file__).resolve().parent / "_protenix_kernel_env_check.py"
    inference = ToolInstance._find_tool_dir("protenix") / "standalone" / "inference.py"
    output = run_in_env("protenix", script=str(check), args=[str(inference)], timeout=1800)
    assert "PROTENIX_CUEQUIVARIANCE_KERNEL_OK" in output, output
