"""tests/structure_prediction_tests/test_structure_prediction.py.

Cross-tool integration tests for structure prediction tools.

Per-tool benchmarks (``benchmark_twice``-based cold/warm timings) live in the
respective ``test_{toolkit}.py`` files alongside any tool-specific tests.
"""

import pytest
from pydantic import ValidationError

from proto_tools.databases import DatasetRegistry, get_dataset_dir
from proto_tools.entities.structures import is_valid_structure
from proto_tools.tools.sequence_alignment.mmseqs2.homology_search import (
    local_search_low_memory_reason,
)
from proto_tools.tools.structure_prediction import (
    AlphaFold2Config,
    AlphaFold2Input,
    AlphaFold2Output,
    AlphaFold3Config,
    AlphaFold3Input,
    AlphaFold3Output,
    Boltz2Config,
    Boltz2Input,
    Boltz2Output,
    Chai1Config,
    Chai1Input,
    Chai1Output,
    Complex,
    ESMFold2Config,
    ESMFold2Input,
    ESMFold2Output,
    ESMFoldConfig,
    ESMFoldInput,
    ESMFoldOutput,
    Mol1Config,
    Mol1Input,
    Mol1Output,
    OpenDDEConfig,
    OpenDDEInput,
    OpenDDEOutput,
    OpenDDEV2Config,
    OpenDDEV2Input,
    OpenDDEV2Output,
    ProtenixConfig,
    ProtenixInput,
    ProtenixOutput,
    RF3Config,
    RF3Input,
    RF3Output,
    StructurePredictionOutput,
    run_alphafold2,
    run_alphafold3,
    run_boltz2,
    run_chai1,
    run_esmfold,
    run_esmfold2,
    run_mol1_prediction,
    run_opendde,
    run_opendde_v2_prediction,
    run_protenix,
    run_rf3_prediction,
)
from proto_tools.tools.structure_prediction.shared_data_models import resolve_chain_ids
from proto_tools.utils.tool_cache import (
    ToolCache,
    _program_tool_cache,
    get_cache_info,
)
from tests.structure_prediction_tests._fasta_helpers import load_all_test_complexes
from tests.tool_infra_tests._metric_helpers import assert_metrics_in_spec
from tests.tool_infra_tests.test_export_functionality import validate_output

# ── Constants ─────────────────────────────────────────────────────────────────

_STRUCTURE_PREDICTORS = {
    "esmfold-prediction": (run_esmfold, ESMFoldInput, ESMFoldConfig, ESMFoldOutput),
    "esmfold2-prediction": (run_esmfold2, ESMFold2Input, ESMFold2Config, ESMFold2Output),
    "alphafold2-prediction": (run_alphafold2, AlphaFold2Input, AlphaFold2Config, AlphaFold2Output),
    "alphafold3-prediction": (run_alphafold3, AlphaFold3Input, AlphaFold3Config, AlphaFold3Output),
    "chai1-prediction": (run_chai1, Chai1Input, Chai1Config, Chai1Output),
    "boltz2-prediction": (run_boltz2, Boltz2Input, Boltz2Config, Boltz2Output),
    "opendde-prediction": (run_opendde, OpenDDEInput, OpenDDEConfig, OpenDDEOutput),
    "opendde-v2-prediction": (run_opendde_v2_prediction, OpenDDEV2Input, OpenDDEV2Config, OpenDDEV2Output),
    "protenix-prediction": (run_protenix, ProtenixInput, ProtenixConfig, ProtenixOutput),
    "rf3-prediction": (run_rf3_prediction, RF3Input, RF3Config, RF3Output),
    "mol1-prediction": (run_mol1_prediction, Mol1Input, Mol1Config, Mol1Output),
}

_FAST_PREDICTORS = ["esmfold-prediction"]


# Short sequences used by batched-inference tests, kept at module level so they
# are visible to all flat functions that share this fixture data.
_BATCHED_TEST_SEQUENCES = [
    "MARFLGL",  # Short sequence
    "GARYTWMK",  # Medium sequence
    "YTWHKLAR",  # Another medium sequence
]


# Pre-load all test complexes at module level (FASTA parsing).
_TEST_COMPLEXES = load_all_test_complexes()


# ── Test parameterization helpers ──────────────────────────────────────────────


def _supports_msa(config_class) -> bool:
    """Check if a config class supports MSA."""
    return hasattr(config_class, "model_fields") and "use_msa" in config_class.model_fields


def _get_complex_entity_types(complexes: list[Complex]) -> set:
    """Get all entity types present in a list of complexes."""
    entity_types = set()
    for comp in complexes:
        entity_types.update(comp.get_entity_type_set())
    return entity_types


def _has_modifications(complexes: list[Complex]) -> bool:
    """Check if any complex has modifications."""
    return any(comp.has_modifications() for comp in complexes)


def _is_compatible_input_for_test(complexes, input_class) -> bool:
    """Check if complexes are compatible with an input class.

    Checks:
    1. Entity types are supported (SUPPORTED_ENTITY_TYPES)
    2. Modifications are allowed if present (ALLOWS_CHAIN_MODIFICATIONS)
    """
    complex_entity_types = _get_complex_entity_types(complexes)
    supported_types = input_class.SUPPORTED_ENTITY_TYPES
    if not complex_entity_types.issubset(supported_types):
        return False

    return not (_has_modifications(complexes) and not input_class.ALLOWS_CHAIN_MODIFICATIONS)


def _uniref30_skip_reason() -> str | None:
    """Skip reason when UniRef30-2302 isn't provisioned; ``None`` if present.

    Local MSA-search variants need the full ColabFold ``uniref30-2302`` DB on
    disk under ``$PROTO_DATABASES_DIR`` (or the registry fallback). On systems
    without it (e.g. CI), local-mode tests skip with a clear reason rather
    than triggering a ~625 GB provisioning download.
    """
    cache = get_dataset_dir("uniref30-2302")
    if not (cache / "uniref30_2302_db.idx_pad.dbtype").exists():
        return (
            f"uniref30-2302 not provisioned at {cache}; local-search variants need ~625 GB "
            "of indexed DB (run setup_databases.py)."
        )
    return None


def _local_search_memory_skip_reason() -> str | None:
    """Skip reason when RAM is below the UniRef30-2302 sequence DB; ``None`` if it fits.

    Mirrors the tool's runtime guard (``local_search_low_memory_reason``): local
    search loads the multi-GB sequence file, so on memory-starved hosts it would
    OOM or crawl under mmap. Returns ``None`` when the DB isn't provisioned (the
    provisioning skip already covers that).
    """
    return local_search_low_memory_reason(DatasetRegistry.get("uniref30-2302"), get_dataset_dir("uniref30-2302"))


def _generate_test_params() -> list:
    """Generate all valid test parameter combinations.

    Outer loop is the tool key so all tests for one predictor run together,
    enabling per-predictor worker release to free GPU memory between models.

    Filters out incompatible combinations based on:
    - Input class SUPPORTED_ENTITY_TYPES
    - Input class ALLOWS_CHAIN_MODIFICATIONS
    - MSA support

    For MSA-capable predictors, generates three variants: cloud (``remote``)
    search, on-disk (``local``) search against UniRef30-2302, and ``without_msa``.
    The ``local`` variant is marked ``extensive`` (runs only under ``--with-ext``)
    because its on-disk mmseqs2 search dominates runtime (~30 min/test on
    memory-constrained hosts); ``remote`` and ``without_msa`` give the same
    folding coverage under a default ``--with-slow`` run. The ``local`` variant also
    skips when UniRef30 isn't provisioned or when the host lacks the RAM for an
    on-disk search.
    """
    params = []
    uniref30_skip = _uniref30_skip_reason()
    local_memory_skip = _local_search_memory_skip_reason()

    for tool_key, (_, input_class, config_class, _output_class) in _STRUCTURE_PREDICTORS.items():
        for test_name, complexes in _TEST_COMPLEXES.items():
            if not _is_compatible_input_for_test(complexes, input_class):
                continue

            supports_msa = _supports_msa(config_class)

            # Generate MSA variants if supported
            if supports_msa:
                for msa_search_mode in ("remote", "local"):
                    marks = []
                    if tool_key not in _FAST_PREDICTORS:
                        marks.append(pytest.mark.slow)
                    if msa_search_mode == "remote":
                        # The first fold per query searches the live ColabFold MMseqs2 server.
                        marks.append(pytest.mark.network)
                    if msa_search_mode == "local":
                        marks.append(pytest.mark.extensive)
                        if uniref30_skip:
                            marks.append(pytest.mark.skip(reason=uniref30_skip))
                        elif local_memory_skip:
                            marks.append(pytest.mark.skip(reason=local_memory_skip))

                    params.append(
                        pytest.param(
                            test_name,
                            tool_key,
                            True,  # use_msa
                            msa_search_mode,
                            id=f"{test_name}-{tool_key}-with_msa-{msa_search_mode}",
                            marks=tuple(marks) if marks else (),
                        )
                    )

            # Collect marks for the without_msa variant (all predictors support this)
            marks = []
            if tool_key not in _FAST_PREDICTORS:
                marks.append(pytest.mark.slow)

            params.append(
                pytest.param(
                    test_name,
                    tool_key,
                    False,  # use_msa
                    None,  # msa_search_mode
                    id=f"{test_name}-{tool_key}-without_msa",
                    marks=tuple(marks) if marks else (),
                )
            )

    return params


# ── Fixtures ───────────────────────────────────────────────────────────────────


# Each test takes a warm worker for its predictor from the session pool (tests/_warm_workers.py),
# which keeps it across tests, and across files, for as long as consecutive tests use it, and
# releases it as soon as the next test does not.
WARM_WORKERS = True


def _folding_config(config_class, use_msa: bool | None):
    """The config test_folding runs a predictor with: ``minimal()``, MSA-compatible when use_msa.

    ``minimal()`` cuts samples, diffusion steps and recycles, and picks a checkpoint that accepts
    MSAs on the MSA path (ESMFold2's full model, say). Default settings are covered by the
    default-config smoke test.
    """
    if use_msa is None:
        return config_class.minimal(verbose=True)
    return config_class.minimal(use_msa=use_msa, verbose=True)


def worker_config_for(params: dict) -> dict:
    """The reload_on_change values a parametrized case runs with, for the suite's run ordering."""
    predictor = _STRUCTURE_PREDICTORS.get(params.get("tool_key"))
    if predictor is None:
        return {}
    config_class = predictor[2]
    use_msa = bool(params.get("use_msa")) if _supports_msa(config_class) else None
    config = _folding_config(config_class, use_msa)
    return {field: getattr(config, field) for field in (config_class.reload_fields() or ())}


@pytest.fixture(autouse=True)
def _persistent_tool_instances(request):
    """Give the test a warm worker for the predictor it runs."""
    from tests import _selection, _warm_workers

    if request.config.getoption("--cpu-only"):
        yield
        return
    toolkit = _warm_workers.toolkit_of(request.node)
    pool = _warm_workers.pool(request.config)
    backend = _selection.warm_backend(request.node)
    if toolkit is not None and pool is not None and backend is not None:
        pool.acquire(toolkit, request.node.nodeid, backend)
    yield


@pytest.fixture
def _release_between_predictors(request):
    """Kept for test_folding's usefixtures: the pool now releases a predictor when the next test uses another."""
    yield


# ── Validation tests (no GPU required) ────────────────────────────────────────


def test_esmfold_input_rejects_invalid_amino_acid():
    with pytest.raises(ValidationError, match="unsupported entity types"):
        ESMFoldInput(complexes=["MKTL!"])


def test_esmfold_input_rejects_sequence_too_long():
    with pytest.raises(ValidationError, match=r"too long|2400"):
        ESMFoldInput(complexes=["M" * 2401])


def test_esmfold_prepare_complexes_enforces_cap_against_linked_length():
    """A multi-chain complex at the bare-sum cap is over the cap once linkers are inserted."""
    # sum(chains) == 2400 clears the field validator, but the 25-residue linker
    # pushes the linked length to 2425, so the model would fold over its hard cap.
    chains = [{"sequence": "M" * 1200, "entity_type": "protein"} for _ in range(2)]
    inputs = ESMFoldInput(complexes=[Complex(chains=chains)])
    with pytest.raises(ValueError, match=r"2425.*max 2400"):
        inputs.prepare_complexes(chain_linker="G" * 25)


def test_esmfold_input_rejects_non_protein_entity():
    with pytest.raises(ValidationError, match=r"unsupported entity types|only supports"):
        ESMFoldInput(complexes=[Complex(chains=[{"sequence": "ATCG", "entity_type": "dna"}])])


def test_structure_prediction_complex_rejects_empty_sequence():
    with pytest.raises(ValueError, match="empty"):
        Complex(chains=[""])


def test_structure_prediction_complex_rejects_entity_types_param():
    with pytest.raises(ValidationError, match="entity_types"):
        Complex(chains=["MKTL"], entity_types=["protein"])


# ── Dict deserialization tests (no GPU required) ────────────────────────────────


def test_normalize_complexes_roundtrip():
    """model_dump() -> model_validate() round-trip exercises the dict branch."""
    original = ESMFoldInput(complexes=["MKTL"])
    dumped = original.model_dump()
    restored = ESMFoldInput.model_validate(dumped)
    assert restored.complexes[0].chains[0].sequence == original.complexes[0].chains[0].sequence


def test_normalize_complexes_rejects_invalid_dict():
    """Invalid dict structure raises ValueError."""
    with pytest.raises(ValidationError):
        ESMFoldInput.model_validate({"complexes": [{"not_chains": "bad"}]})


def test_normalize_complexes_roundtrip_with_modifications():
    """Round-trip with modifications exercises both dict branches."""
    original = ProtenixInput(complexes=[Complex(chains=[{"sequence": "MKTL", "modifications": [(1, "MSE")]}])])
    dumped = original.model_dump()
    restored = ProtenixInput.model_validate(dumped)
    assert restored.complexes[0].chains[0].modifications[0].modification_code == "MSE"


# ── Primary folding test (GPU) ─────────────────────────────────────────────────


class _Mmseqs2OnlyCache(ToolCache):
    """A :class:`ToolCache` that admits ``mmseqs2-homology-search`` entries and nothing else.

    Every MSA folding parametrization asks its predictor to run its own homology search, and the same
    handful of complexes recur across predictors — so each search is recomputed once per predictor for
    input it has already seen. Locally that is the dominant cost of the suite; remotely it is repeat
    traffic to the public ColabFold server for answers already received, which is worth not sending
    regardless of what it saves in wall clock.

    Structure predictors are cacheable too, though, and serving a cached *prediction* would hollow out
    the very thing these tests assert. Filtering on ``tool_key`` keeps the saving confined to the MSA
    search: every predictor still folds for real. Both cache paths route through ``get``/``set`` with
    the tool key (the per-item path for iterable tools via ``cache_strip_items`` / ``cache_store_items``,
    and the whole-output path otherwise), so overriding the pair covers both.
    """

    _CACHED_TOOL = "mmseqs2-homology-search"

    def get(self, tool_key: str, cache_key: str) -> object | None:
        """Return a cached entry, but only for the homology search."""
        if tool_key != self._CACHED_TOOL:
            return None
        return super().get(tool_key, cache_key)

    def set(self, tool_key: str, cache_key: str, result: object) -> None:
        """Store an entry, but only for the homology search."""
        if tool_key != self._CACHED_TOOL:
            return
        super().set(tool_key, cache_key, result)


@pytest.fixture(scope="session")
def _msa_search_cache():
    """One MSA-search cache shared by every MSA folding parametrization, released when they finish.

    MSAs are held in memory, so the entries are dropped once the last parametrization has run rather
    than left resident for whatever the session does afterwards.
    """
    cache = _Mmseqs2OnlyCache()
    try:
        yield cache
    finally:
        cache.clear()


@pytest.fixture
def _share_msa_search(request, _msa_search_cache):
    """Serve repeat homology searches from cache across the MSA folding parametrizations.

    Covers both search modes. ``search_mode`` is part of the cache key, so local and remote occupy
    separate entries and each mode still performs one real search per distinct query — neither surface
    is served the other's answer, and neither goes untested.

    Left unset for the ``without_msa`` parametrizations, which never reach the search, and for every
    other test in the module — notably ``test_folding_cache``, which installs its own cache and asserts
    exact entry counts.
    """
    callspec = getattr(request.node, "callspec", None)
    if callspec is None or callspec.params.get("msa_search_mode") is None:
        yield
        return
    token = _program_tool_cache.set(_msa_search_cache)
    try:
        yield
    finally:
        _program_tool_cache.reset(token)


@pytest.mark.uses_gpu
@pytest.mark.usefixtures("_release_between_predictors", "_share_msa_search")
@pytest.mark.parametrize(
    "test_name,tool_key,use_msa,msa_search_mode",
    _generate_test_params(),
)
def test_folding(test_name, tool_key, use_msa, msa_search_mode):
    complexes = _TEST_COMPLEXES[test_name]

    run_func, input_class, config_class, _output_class = _STRUCTURE_PREDICTORS[tool_key]

    # Create input (should always succeed since we filtered incompatible combinations)
    inputs = input_class(complexes=complexes)

    # Create config with MSA settings if supported
    if _supports_msa(config_class):
        config = _folding_config(config_class, use_msa)

        if use_msa and msa_search_mode is not None:
            from proto_tools.tools.sequence_alignment.mmseqs2.homology_search import (
                Mmseqs2HomologySearchConfig,
            )

            config.msa_search_config = Mmseqs2HomologySearchConfig(search_mode=msa_search_mode, verbose=True)
    else:
        config = _folding_config(config_class, None)

    output = run_func(inputs, config)

    validate_output(output)

    assert isinstance(output, StructurePredictionOutput), f"Output is not a StructurePredictionOutput: {output}"

    num_predicted_structures = len(output.structures)
    assert num_predicted_structures == len(complexes), (
        f"Input contained {len(complexes)} complexes, but output contains "
        f"{num_predicted_structures} predicted structures"
    )

    for i, structure in enumerate(output.structures):
        if not is_valid_structure(structure.structure_cif):
            pytest.fail(f"Predicted structure {i} is not valid: {structure.structure_cif}")

    assert_metrics_in_spec(output)

    # Chain types come from the input complex, whatever the predictor's file says.
    for complex_, structure in zip(complexes, output.structures, strict=True):
        expected = {
            cid: chain.entity_type
            for chain, cid in zip(complex_.chains, resolve_chain_ids(complex_.chains), strict=True)
        }
        assert structure.get_chain_types() == expected, f"{tool_key} chain types differ from the input"
        assert structure.num_chains == sum(kind != "ligand" for kind in expected.values())


# ── Cache test (GPU) ───────────────────────────────────────────────────────────


@pytest.mark.uses_gpu
def test_folding_cache():
    """Test caching functionality of structure prediction tools using ESMFold.

    Directly manipulates the _program_tool_cache ContextVar to activate the
    cache for this test only. This is the intended test-time API for the cache
    infrastructure; there is no higher-level public equivalent.
    """
    # Create short test complexes
    complexes_first_pass = [["MAR"], ["GAR"], ["YTW"]]
    complexes_second_pass = [["MAR"], ["GAR"], ["YTW"], ["MAT"]]

    cache = ToolCache()
    _program_tool_cache.set(cache)

    try:
        complexes = [Complex(chains=chain) for chain in complexes_first_pass]
        inputs = ESMFoldInput(complexes=complexes)
        output_first_pass = run_esmfold(inputs=inputs, config=ESMFoldConfig())

        validate_output(output_first_pass)

        assert len(output_first_pass.structures) == 3

        # Cache should have three entries (one per complex)
        cache_info = get_cache_info()
        assert cache_info["total_entries"] == 3

        # Run the second pass with overlapping complexes
        complexes = [Complex(chains=chain) for chain in complexes_second_pass]
        inputs = ESMFoldInput(complexes=complexes)
        output_second_pass = run_esmfold(inputs, ESMFoldConfig())

        validate_output(output_second_pass)

        assert len(output_second_pass.structures) == 4

        # Cache should have four entries (first three were cached, one new)
        cache_info = get_cache_info()
        assert cache_info["total_entries"] == 4

        # Verify structures are consistent; first three should match exactly
        assert output_second_pass.structures[0].structure_cif == output_first_pass.structures[0].structure_cif
        assert output_second_pass.structures[1].structure_cif == output_first_pass.structures[1].structure_cif
        assert output_second_pass.structures[2].structure_cif == output_first_pass.structures[2].structure_cif

    finally:
        _program_tool_cache.set(None)


# ---------------------------------------------------------------------------
# Batched ESMFold inference tests (GPU)
# ---------------------------------------------------------------------------


@pytest.mark.uses_gpu
def test_batched_vs_individual_inference_consistency():
    """Batched and per-sequence ESMFold results should agree within tolerance.

    For properly masked metrics (pLDDT, PTM), values should be close.
    Tolerance is loose enough to allow normal numerical variation from
    padding/half-precision/GPU non-determinism, but tight enough to catch
    bugs such as wrong dimension slicing (which would produce completely wrong
    values).
    """
    complexes = [Complex(chains=[seq]) for seq in _BATCHED_TEST_SEQUENCES]

    # Run batched inference (all sequences in one call)
    batched_input = ESMFoldInput(complexes=complexes)
    batched_config = ESMFoldConfig(
        max_batch_residues=10000,  # High limit to force all into one batch
    )
    batched_output = run_esmfold(batched_input, batched_config)

    validate_output(batched_output)
    assert_metrics_in_spec(batched_output)

    assert len(batched_output.structures) == len(_BATCHED_TEST_SEQUENCES)

    # Run individual inference (one sequence at a time)
    individual_outputs = []
    for i, seq in enumerate(_BATCHED_TEST_SEQUENCES):
        single_complex = [Complex(chains=[seq])]
        single_input = ESMFoldInput(complexes=single_complex)
        single_output = run_esmfold(single_input, ESMFoldConfig())

        assert single_output.success, f"Individual ESMFold failed for sequence {i}"
        individual_outputs.append(single_output.structures[0])

    for i, (batched_struct, individual_struct) in enumerate(
        zip(batched_output.structures, individual_outputs, strict=False)
    ):
        batched_metrics = batched_struct.metrics
        individual_metrics = individual_struct.metrics

        assert batched_metrics["avg_plddt"] == pytest.approx(individual_metrics["avg_plddt"], rel=0.10, abs=0.05), (
            f"Sequence {i}: avg_plddt mismatch "
            f"(batched={batched_metrics['avg_plddt']}, "
            f"individual={individual_metrics['avg_plddt']})"
        )

        assert batched_metrics["ptm"] == pytest.approx(individual_metrics["ptm"], rel=0.10, abs=0.02), (
            f"Sequence {i}: ptm mismatch (batched={batched_metrics['ptm']}, individual={individual_metrics['ptm']})"
        )

        if batched_metrics.get("avg_pae") is not None:
            assert batched_metrics["avg_pae"] == pytest.approx(individual_metrics["avg_pae"], rel=0.10, abs=0.05), (
                f"Sequence {i}: avg_pae mismatch "
                f"(batched={batched_metrics['avg_pae']}, "
                f"individual={individual_metrics['avg_pae']})"
            )

        assert is_valid_structure(batched_struct.structure_cif), f"Sequence {i}: Batched structure is invalid"
        assert is_valid_structure(individual_struct.structure_cif), f"Sequence {i}: Individual structure is invalid"


@pytest.mark.uses_gpu
def test_batched_multichain_complexes():
    """Batched ESMFold correctly handles multi-chain complexes."""
    multichain_complexes = [
        Complex(chains=["MARFGL", "GARYTWM"]),  # 2 chains
        Complex(chains=["YTWHK"]),  # 1 chain
        Complex(chains=["LAR", "FGM", "VLS"]),  # 3 chains
    ]

    batched_input = ESMFoldInput(complexes=multichain_complexes)
    batched_config = ESMFoldConfig(max_batch_residues=10000)
    batched_output = run_esmfold(batched_input, batched_config)

    validate_output(batched_output)

    assert len(batched_output.structures) == len(multichain_complexes)

    expected_chain_counts = [2, 1, 3]
    for i, (structure, expected_chains) in enumerate(
        zip(batched_output.structures, expected_chain_counts, strict=False)
    ):
        assert is_valid_structure(structure.structure_cif), f"Structure {i} is invalid"
        assert structure.num_chains == expected_chains, (
            f"Structure {i}: expected {expected_chains} chains, got {structure.num_chains}"
        )
