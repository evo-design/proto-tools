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

### Metric ranges

Every tool run in a `uses_env` test or a benchmark, local or on Modal, has its metrics checked against their
declared spec: range, type, finite values, presence when `availability` is `"always"`, and — for a class that
picks its headline per run via `primary_metric_for` — that `primary_metric` names a metric the run emitted. A violation fails
the test, so no test has to ask for it (`tests/_metric_ranges.py`). Results served from cache are not checked
again. Call `assert_metrics_in_spec(result)` only where the check does not reach, such as a live test of an
in-process tool.

## Markers

Canonical reference is `pyproject.toml [tool.pytest.ini_options].markers`. Tool-author cheat sheet:

- **`@pytest.mark.uses_env`**: Tests that build or run a tool env on CPU (`ToolInstance.dispatch()`, `run_in_env`). Run by default. `--no-envs` skips them, as CI's unit jobs do. Every `uses_gpu` test is marked `uses_env` automatically. A test that also calls a live service gets `network` too
- **`@pytest.mark.uses_gpu`**: Tests calling `ToolInstance.dispatch()` for GPU tools. Auto-skipped when no GPU of any kind is visible. Implies environment requirement, and is marked `uses_env` automatically. Do not add it by hand. Optional arg `@pytest.mark.uses_gpu(n)` requires `n` visible GPUs of one kind. Mark every test that needs more than one GPU with its count: `--multi-gpu` runs exactly the tests with `n >= 2`, slow ones included, since `-m` cannot select on the count. See [GPU kinds](#gpu-kinds)
- **`@pytest.mark.uses_cpu`**: CPU-only test. Optional arg `@pytest.mark.uses_cpu(n)` requires `n` CPUs (matches what `ToolPool._detect_cpus` would see)
- **`@pytest.mark.requires_credential("ENV_VAR", ...)`**: The test needs these credentials, by the environment variable a `ConfigField(credential=...)` falls back to (`GI_API_KEY`, `NCBI_API_KEY`, `SYNBIOHUB_PASSWORD`, ...). It is skipped at collection unless every one is set, and a blank value counts as unset. Each name must be a credential some tool config declares, so a typo fails the run instead of skipping the test forever. Use it rather than an in-body `os.environ` check. A credential being declared does not make a tool need it (NCBI's key only raises rate limits), so mark only the tests that cannot run without it.
- **`@pytest.mark.network`**: Tests that call a live external service (NCBI, UniProt, RCSB, EBI, Ensembl, remote Foldseek, ...) rather than a mocked transport. Skipped unless `--with-network` is passed. Not enabled by `--with-slow` or `--with-ext`, so an upstream queue or outage never decides how long a run takes. Mark the test (or the module with `pytestmark`) whenever it would fail with the network blocked
- **`@pytest.mark.slow`**: Tests that may take several minutes. Skipped by default. Run with `--only-slow` or `--with-slow`
- **`@pytest.mark.extensive`**: Combinatorial tests (e.g. every tool × device transition). Skipped unless `--with-ext` (or `--with-extensive`) is passed
- **`@pytest.mark.benchmark('<tool-key>')`**: E2E benchmark for one tool. Required arg. Skipped by default. Opt in via `--benchmark` (or `--benchmark-report` / `--benchmark-app`), and narrow with `--tool` and `--toolkit`, which read the marker's tool. Each benchmark runs on every backend its tool implements (see "Choosing a backend"). `--benchmark-app=in-process --use-modal` benchmarks every tool one Modal app serves. Not enabled by `--with-slow` or `--only-slow`
- **`@pytest.mark.skip_ci`**: For tests requiring optional/external dependencies not in `pyproject.toml`, and for tests whose duration is a real stall or timeout window being slept out rather than work being done. Do not add for core deps, or for tests that submit jobs to shared public compute services (e.g. EBI Job Dispatcher), whose fair-use policies block automated submitters
- **`@pytest.mark.include_in_env_report`**: Applied automatically by `test_env_report.py` parametrization. Do not add manually
- **`@pytest.mark.test_on_platforms('x86_64', ...)`**: Restrict to specific architectures
- **`@pytest.mark.tests_tool('<tool-key>', ...)`**: The tools a test tests, only where inference cannot find them. See [Selecting by tool](#selecting-by-tool)
- **`@pytest.mark.pins_backend('<backend>', ...)`**: Every backend a test pins in its calls. A guard enforces it. See [Choosing a backend](#choosing-a-backend)

## Gate flags

Every flag that changes which tests run falls into one of three families, and the name says which.
Read the prefix before composing a command.

| Family | Flags | Meaning |
|---|---|---|
| `--with-*` | `--with-slow`, `--with-ext` (`--with-extensive`), `--with-network` | **ALSO** run something the suite skips by default. Narrows nothing: everything that already ran still runs. |
| `--only-*` | `--only-slow`, `--benchmark`, `--multi-gpu`, `--env-report` | **ONLY** that kind of test. Everything else is skipped or deselected. |
| `--no-*`, `--*-only` | `--no-envs`, `--skip-ci`, `--cpu-only`, `--gpu-only` | **SKIP** something that runs by default. |

The distinction matters because a `--with-*` flag on its own is a full-suite run. `pytest
--with-network` runs all ~23900 tests and additionally un-skips the ~355 network ones; it does not
run the network tests alone. To get only those, compose the gate with `-m`:

```bash
pytest --with-network               # the whole suite, plus the network tests
pytest --with-network -m network    # only the network tests
```

That composition is the general pattern: the `--with-*` flag opens the gate, `-m` narrows the
selection. `--only-slow` exists because `-m slow` alone cannot work, since the default slow gate
would skip everything it selected.

Two couplings worth knowing: `--with-ext` implies `--with-slow`, and `--benchmark` bypasses the slow
gate for benchmark-marked tests only. Nothing implies `--with-network`, deliberately, so an upstream
queue or outage never decides how long a run takes.

## GPU kinds

A `uses_gpu` test runs on whichever GPU kind is available (`cuda` or `mps`), so pass an explicit
`device="gpu"`. Never leave `device` unset: on a Mac it falls back to CPU and runs the full model
there. Tests tied to a specific kind (DeviceManager, multi-GPU, `CUDA_VISIBLE_DEVICES`, pinning, or
`run_in_env` calls) pin it via `uses_gpu(n, kind="cuda")`. `test_uses_gpu_device_kinds.py` rejects
explicit `cuda` device arguments in tests without a pinned `kind`, and rejects a `kind=` that is
not in `ACCELERATOR_KINDS` — a misspelling would otherwise drop the test out of those same
checks instead of failing. `--skip-ci` hides all GPU kinds.

Unpinned `uses_gpu` tests auto-skip when setup or execution raises a backend refusal (via
`find_backend_error`) indicating only that the required device kinds aren't visible here (e.g. a
CUDA-only tool on a Mac). Any other refusal fails, and pinned tests never skip for visibility.

Both `uses_env` and `uses_gpu` tests (pinned or unpinned) also auto-skip on `BackendHardwareError`
(e.g. an older GPU driver). For multi-backend refusals, the test skips only if every backend failed
for a skippable reason (hardware or invisible kind). If an unset `device` retried on CPU and failed
because the backend has no CPU build, skip eligibility is judged from the original GPU refusal.
`IncompatibleConfigSettingError` always fails.

## Environment reports

`--env-report` runs one smoke test per toolkit and backend that has its own environment (`reference`
for `standalone/`, plus each `standalone_<backend>/` folder). Each test pins its backend and runs
the example input for the lowest-GPU tool supporting it. Unsupported backends on the current host
appear as skipped rows with their refusal reason. Results are keyed by `(tool, backend)` and `-k`
runs merge into the existing report; filter by `{tool_key}-{backend}` (e.g. `-k mock-mps-tool` or
`-k mock_metal`).

## Selecting by tool

Tests are mapped to tools and toolkits automatically (`tested_tool_keys` and `toolkit_of` in
`tests/_warm_workers.py`) from `@pytest.mark.tests_tool(...)`, test parameters (`ToolSpec`, tool
key, or tool function), or direct tool calls in the test body. Multi-tool tests belong to every
tool they call; toolkit-only tests (like `run_in_env("boltz2", ...)`) belong only to their toolkit;
entity and device tests belong to neither. Add `@pytest.mark.tests_tool` only when automatic
inference cannot detect the tool.

`--tool` and `--toolkit` (`tests/_selection.py`) are repeatable and unioned:

| Option | What runs |
|---|---|
| `--tool KEY` | Tests covering tool `KEY` (e.g. `boltz2-prediction`). |
| `--toolkit NAME` | Tests covering any tool in `NAME`, plus toolkit-only tests for `NAME`. |

## Choosing a backend

Without `--backend`, tests leave `config.backend` unset and resolve normally (preferred platform
backend if compatible, else `reference`), running each test once.

`--backend` targets specific backends and combines with `--tool` and `--toolkit`:

| Option | What runs |
|---|---|
| `--backend NAME` (aliases accepted) | `uses_env` (including `uses_gpu`) tests for tools implementing `NAME`, plus tests marked `pins_backend(..., NAME, ...)`, running once on `NAME`. Toolkit-only tests run if any tool in that toolkit implements `NAME`. Non-env unit tests are deselected. |
| `--backend all` | Names every backend rather than narrowing to one, so it does not narrow selection either: non-env tests are kept and run once, as without `--backend`. Unmarked env tests expand into one parametrized copy per supported backend (`test_x[reference]`, `test_x[a-mock_metal]`). Filter copies with `-k` (not full node IDs, which pytest checks before expansion); pytest's initial "N selected" count also excludes expanded copies. `pins_backend` tests run once. |

Tests belonging to neither a tool nor a toolkit default to `reference`. Selected tests run with
`PROTO_BACKEND=<backend>` and `PROTO_BACKEND_STRICT=1`, so unset backends target that backend and
refusals raise instead of falling back (hardware refusals skip; setting refusals fail). Toolkit-only
tests skip when the tool lacks the backend, while nested calls to other toolkits (such as MSA
searches) resolve normally. Warm workers are grouped per backend so copies run back to back.
`--backend` combines with `--use-modal`, reaching the container through `PROTO_BACKEND`. A benchmark
run there without `--backend` runs each benchmark once, on whichever backend the deployment resolves,
so refreshing a deployment's benchmarks on every backend it serves needs `--backend all`.

```bash
pytest --toolkit boltz2 --with-slow --with-ext --backend colabfold   # boltz2's colabfold tests, on colabfold
pytest --tool boltz2-prediction --with-slow --with-ext --backend all  # boltz2-prediction's tests, on each backend
```

Any test that pins a backend (`config.backend`, `ToolInstance(..., backend=...)`, or
`run_in_env(..., backend=...)`, which defaults to `reference`) must declare all pinned backends in
`@pytest.mark.pins_backend(...)`. A guard fails the test if it uses an undeclared backend under
`--backend`, or an undeclared non-`reference` `config.backend` without `--backend` (checked only
for the test's own toolkits).

```python
@pytest.mark.pins_backend("reference", "mock_metal")
def test_reference_and_mock_metal_workers_run_side_by_side(): ...
```

Benchmark mode (`--benchmark`, `--benchmark-report`, `--benchmark-app`) runs across all backends by
default (like `--backend all`), plus non-env benchmarks once each. `--backend NAME` narrows it.
`--benchmark-report` writes one file per tool with a section per backend, updating only measured
sections so skips never overwrite existing results. Under `--use-modal`, each benchmark runs once on
its deployment.

With `--env-report`, all backends are reported by default. `--backend NAME` narrows to that backend
(deleting only that backend's envs and merging its rows into the report). `--tool` and `--toolkit`
do not apply; use `-k` to filter.

## Unverified platforms

The suite sets `PROTO_STRICT_PLATFORMS=1` for `uses_env` (and `uses_gpu`) tests and benchmarks, turning
unverified platforms in `platforms.yaml` into `UnverifiedPlatformWarning` skips before env creation (see
`notes/tool-environments.md`). Subprocess and CLI calls inherit it; other tests never build envs. Under
`--use-modal`, a benchmark dispatched to its deployment builds nothing here, so it runs on any platform.
Pass `--try-unverified-platforms` (implied by `--env-report`) to unset it and allow builds while
verifying a new platform.

## Upstream outages

A declared `Outage` (see `notes/error-handling.md`) gets a recovery probe: the integration test for
the affected mode, run with `monkeypatch.setenv("PROTO_IGNORE_OUTAGES", "1")` under
`@pytest.mark.xfail(strict=True, raises=<the upstream's error>)`. While the outage lasts it XFAILs.
Once the upstream recovers it passes, strict xfail fails the next integration run (the `run-integration`
label or a manual trigger; nothing runs on a schedule), and the fix is to
delete the `Outage` and the marker.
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
python scripts/run_tests_multi_gpu.py --out runs/today --weights shard_weights.json -- tests --with-slow --with-ext
```

It runs in two phases (`tests/_gpu_shards.py`):

1. **Parallel**: one pytest per GPU, each seeing only its own. A shard holds whole toolkits, so no toolkit's env or weights are loaded by two processes, and tests that run no tool stay together in one shard.
2. **Serial**: tests that need more than one GPU (`uses_gpu(n)` with `n >= 2`) and `tests/tool_infra_tests/test_device_manager/` then run once, with every GPU visible. This phase is mostly the lifecycle test, which loads every toolkit, so it runs last, when the shards have left their envs and weights in the file cache.

Shards are balanced longest-first on the weights file. Every test lands in exactly one phase and shard. `--gpu-phase serial|parallel` and `--shard K/N` select them directly. Env builds and weight downloads hold cross-process locks under `PROTO_HOME`, so concurrent shards wait for each other rather than collide. The runner writes each shard's output, JUnit file and warm-worker report, plus `merged.xml` and `summary.json`, to `--out`. Each shard's proto log goes to a separate `--out/logs_<shard>/`, so to resume one, pass that log to `scripts/list_incomplete_tests.py`.
