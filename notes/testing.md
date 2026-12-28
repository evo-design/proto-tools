# Test Conventions

This note covers the conventions for writing tests in proto-tools, including structure, assertions, markers, and naming.

All tests use **flat functions** (no test classes). Follow these patterns when writing new tests.

## Structure

- **One-liner module docstring**: `"""Tests for {tool/entity name}."""`
- **No `from __future__ import annotations`** anywhere in the codebase
- **Flat functions only**: No `class Test*`. Use descriptive function names (e.g., `test_blast_search_exact_match`)
- **Section separators**: Use `# ── Section name ──...` for groups. Use `# ---------------------------------------------------------------------------` + `# Integration tests` for the integration boundary
- **File ordering**: Unit tests first, then the integration boundary separator, then integration/GPU tests
- **Module-level fixtures**: Use `@pytest.fixture` at module level, not inside classes. Use `scope="module"` for expensive setup
- **Module-level constants**: Deduplicate repeated values as `_PREFIXED` constants (e.g., `_SETUP_SH`, `_CRISPR_SEQUENCE`)
- **Test directory naming**: `tests/{category}_tests/` matching `tools/{category}/`
- **Registry-wide contracts**: some tests run every registered tool of a kind, so a new tool is
  checked from its first commit. `tests/structure_prediction_tests/test_msa_contract.py` runs each
  tool whose input takes `msas` against a set of MSA bundle shapes with its worker stubbed. A new
  MSA-taking tool needs an entry in its `_STUBS`.

## Assertions

- **Specific exception matching**: Always use `pytest.raises(ExceptionType, match="...")`. Never use bare `pytest.raises(Exception)`. For Pydantic `ge=N` constraints, match `"greater than or equal to N"`
- **No trivial tests**: Don't test that Pydantic stores default values. Test computed properties, validators, normalization, and error cases
- **`tmp_path` over `tempfile`**: Use pytest's built-in `tmp_path` fixture

## Markers

Canonical reference is `pyproject.toml [tool.pytest.ini_options].markers`. Tool-author cheat sheet:

- **`@pytest.mark.uses_env`**: Tests that build or run a tool env on CPU (`ToolInstance.dispatch()`, `run_in_env`). Run by default. `--no-envs` skips them, as CI's unit jobs do. Every `uses_gpu` test is marked `uses_env` automatically. A test that also calls a live service gets `network` too
- **`@pytest.mark.uses_gpu`**: Tests calling `ToolInstance.dispatch()` for GPU tools. Auto-skipped when no GPU of any kind is visible. Implies environment requirement, and is marked `uses_env` automatically. Do not add it by hand. Optional arg `@pytest.mark.uses_gpu(n)` requires `n` visible GPUs of one kind. Mark every test that needs more than one GPU with its count: `--multi-gpu` runs exactly the tests with `n >= 2`, slow ones included, since `-m` cannot select on the count. See [GPU kinds](#gpu-kinds)
- **`@pytest.mark.uses_cpu`**: CPU-only test. Optional arg `@pytest.mark.uses_cpu(n)` requires `n` CPUs (matches what `ToolPool._detect_cpus` would see)
- **`@pytest.mark.requires_credential("ENV_VAR", ...)`**: The test needs these credentials, by the environment variable a `ConfigField(credential=...)` falls back to (`GI_API_KEY`, `NCBI_API_KEY`, `SYNBIOHUB_PASSWORD`, ...). It is skipped at collection unless every one is set, and a blank value counts as unset. Each name must be a credential some tool config declares, so a typo fails the run instead of skipping the test forever. Use it rather than an in-body `os.environ` check. A credential being declared does not make a tool need it (NCBI's key only raises rate limits), so mark only the tests that cannot run without it.
- **`@pytest.mark.network`**: Tests that call a live external service (NCBI, UniProt, RCSB, EBI, Ensembl, remote Foldseek, ...) rather than a mocked transport. Skipped unless `--network` is passed. Not enabled by `--all` or `--ext`, so an upstream queue or outage never decides how long a run takes. Mark the test (or the module with `pytestmark`) whenever it would fail with the network blocked
- **`@pytest.mark.slow`**: Tests that may take several minutes. Skipped by default. Run with `--slow` or `--all`
- **`@pytest.mark.extensive`**: Combinatorial tests (e.g. every tool × device transition). Skipped unless `--ext` (or `--extensive`) is passed
- **`@pytest.mark.benchmark('<tool-key>')`**: E2E benchmark for one tool. Required arg. Skipped by default. Opt in via `--benchmark` (or `--benchmark-report` / `--benchmark-tool` / `--benchmark-toolkit` / `--benchmark-app`). `--benchmark-app=in-process --use-modal` benchmarks every tool one Modal app serves. Not enabled by `--all` or `--slow`
- **`@pytest.mark.skip_ci`**: Only for tests requiring optional/external dependencies not in `pyproject.toml`. Do not add for core deps, or for tests that submit jobs to shared public compute services (e.g. EBI Job Dispatcher), whose fair-use policies block automated submitters
- **`@pytest.mark.include_in_env_report`**: Applied automatically by `test_env_report.py` parametrization. Do not add manually
- **`@pytest.mark.test_on_platforms('x86_64', ...)`**: Restrict to specific architectures

## GPU kinds

A `uses_gpu` test runs on whichever GPU kind the machine has (cuda or mps), so it passes an explicit `device="gpu"`. Never leave the default: on a Mac it falls back to cpu and runs the real model there. A test about one kind (DeviceManager, multi-GPU, `CUDA_VISIBLE_DEVICES`, pinning, a `run_in_env` call, which resolves `gpu` among its backend's kinds) pins it with `uses_gpu(n, kind="cuda")`. `test_uses_gpu_device_kinds.py` refuses a cuda device argument in a test without a kind. `--skip-ci` hides every kind.

A `uses_gpu` test without a kind skips when its setup or call raises a backend refusal (found with `find_backend_error`) that only says its kinds are not visible here, such as a cuda-only tool on a Mac. Any other refusal fails, including one on a visible kind. A pinned test never skips this way.

A `uses_env` or `uses_gpu` test, pinned or not, also skips when a backend's own hardware check refuses (`BackendHardwareError`), such as a driver too old for the backend. Each backend is judged on its own: the test skips when every backend refused for one of these reasons, so one refusing the hardware and another an invisible kind still skips. A call that leaves `device` unset retries on cpu when the GPU refuses it; when the backend has no cpu entry, that retry is judged by the GPU refusal it came from. A refusal of the config's settings (`IncompatibleConfigSettingError`) always fails.

## Environment reports

`--env-report` runs one smoke test per toolkit and backend with its own environment: `reference` for `standalone/`, and each backend with a `standalone_<backend>/` folder. Each test pins its backend and runs the example of a tool whose config lists it, the one needing the fewest GPUs. A backend this machine cannot run shows as a skipped row with the reason. The report has one row per tool and backend, and a `-k` run merges its rows into the existing report by both. Select with `-k` on the test ID, `{tool_key}-{backend}`, as in `-k mock-mps-tool` or `-k mock_metal`.

## Unverified platforms

The suite sets `PROTO_STRICT_PLATFORMS=1` for `uses_env` tests (every `uses_gpu` test is one), so a tool env on a platform its `platforms.yaml` does not list raises `UnverifiedPlatformWarning` before it builds (see "Verified platforms" in `notes/tool-environments.md`). Subprocess and CLI calls inherit it. Such a test skips with the warning's message. Other tests never build an env, so for them it stays a log line or a warning. `--try-unverified-platforms` (implied by `--env-report`) leaves the variable unset, so the message is logged and the build proceeds. Use it to verify a toolkit before adding the platform to its `platforms.yaml`.

## Upstream outages

A declared `Outage` (see `notes/error-handling.md`) gets a recovery probe: the integration test for
the affected mode, run with `monkeypatch.setenv("PROTO_IGNORE_OUTAGES", "1")` under
`@pytest.mark.xfail(strict=True, raises=<the upstream's error>)`. While the outage lasts it XFAILs.
once the upstream recovers it passes, strict xfail fails the nightly integration run, and the fix is to
delete the `Outage` and the marker. Example: `test_alphafold_db_msa_outage_recovery_probe`.
`tests/style_consistency_tests/test_outage_declarations.py` evaluates every scoped outage's `when` on the
tool's example input and default config, and requires `False`: a scoped outage the defaults reach refuses
every default call, the example, and the hosted smoke run, so declare it with `affects=None` or change the
default or example instead.

## Naming

- **Validation tests**: `test_{model}_rejects_{what}`
- **Property tests**: `test_{model}_{property}`
- **Export tests**: `test_export_{format}`
- **Integration tests**: `test_{tool}_{scenario}`

## Test order randomization

`pytest-randomly` is installed, but this suite disables its reordering by default. Pass `--random-order` to shuffle test order and catch hidden inter-test dependencies. The seed is printed in the test header. Reproduce a specific order with `--randomly-seed=N`.

## Running on several GPUs at once

A GPU run is mostly one toolkit loading on one GPU while the others sit idle. `scripts/run_tests_multi_gpu.py` uses them all at once:

```bash
python -m tests._gpu_shards weights last_run.xml shard_weights.json   # per-test seconds, for balancing
python scripts/run_tests_multi_gpu.py --out runs/today --weights shard_weights.json -- tests --all --ext
```

It runs in two phases (`tests/_gpu_shards.py`):

1. **Parallel**: one pytest per GPU, each seeing only its own. A shard holds whole toolkits, so no toolkit's env or weights are loaded by two processes, and tests that run no tool stay together in one shard.
2. **Serial**: tests that need more than one GPU (`uses_gpu(n)` with `n >= 2`) and `tests/tool_infra_tests/test_device_manager/` then run once, with every GPU visible. This phase is mostly the lifecycle test, which loads every toolkit, so it runs last, when the shards have left their envs and weights in the file cache.

Shards are balanced longest-first on the weights file. Every test lands in exactly one phase and shard. `--gpu-phase serial|parallel` and `--shard K/N` select them directly. Env builds and weight downloads hold cross-process locks under `PROTO_HOME`, so concurrent shards wait for each other rather than collide. The runner writes each shard's output, JUnit file and warm-worker report, plus `merged.xml` and `summary.json`, to `--out`. Each shard's proto log goes to a separate `--out/logs_<shard>/`, so to resume one, pass that log to `scripts/list_incomplete_tests.py`.
