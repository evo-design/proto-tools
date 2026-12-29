# Execution Backends

A backend is an execution engine for a tool. Every tool supports `reference` (its upstream
implementation), and toolkits can also ship alternative backends—such as a faster native engine
for the same model. This note explains how configs declare backends and compatibility rules, how
calls resolve a backend and device, and how backend-specific workers and environments are laid out.

Code: `proto_tools/backends/` (registry and errors), `proto_tools/utils/base_config.py` (config
layer), the backend step in `ToolRegistry`'s wrapper, and `ToolInstance` (folders, envs, workers).

## Registry

`BackendSpec` describes a backend:

| Field | Meaning |
|---|---|
| `name` | Identifier used in `config.backend` and `PROTO_BACKEND`. Lowercase identifier without `__`, and not `helpers`. |
| `hardware_reason(device)` | Returns why this machine cannot run the backend on `device`, or `None`. Checks host capabilities (driver, GPU architecture, OS); device kind is checked separately. |
| `preferred_on` | Platform keys (`platform_key()`, e.g. `darwin-arm64`) where automatic resolution tries this backend before `reference`. |
| `aliases` | Alternative names accepted wherever a backend is named (e.g. `colabfold-metal` for `colabfold_metal`). Lowercase, hyphens allowed. |

`register_backend(spec)` registers a backend and `get_backend(name)` looks it up. Re-registering an
identical spec is a no-op; registering a conflicting spec under an existing name raises. `reference`
is pre-registered with no hardware checks. Supported device kinds vary per tool, so they live on
each tool's config.

Define shared backends in `proto_tools/backends/<name>.py` and single-toolkit backends in that
toolkit's `_backend.py`. Aliases are global and unique—`register_backend` rejects any collision with
an existing backend name or alias, and an alias always maps to the same backend across platforms.

A backend name (or alias) is valid for a tool only if that tool implements it. Aliases are
normalized to the canonical backend name in `config.backend` and on `ToolInstance`. Unknown names
fail with `"<tool>: invalid backend 'mock_metla'; valid backends: reference, mock_metal (aliases:
mock-metal)"`. The same validation applies to toolkit entry points (`ToolInstance`, `get`,
`persist_tool`, `run_in_env`, `eject-standalone --backend`), which accept any backend implemented by
at least one tool in the toolkit. JSON schemas list aliases after canonical names.

`PROTO_BACKEND` applies process-wide, so its handling is softer:
- An unregistered backend name raises immediately.
- If a tool doesn't implement that backend (or can't run the call on it), proto-tools logs a warning
  and falls back to automatic resolution.
- Set `PROTO_BACKEND_STRICT=1` to raise the refusal instead of falling back (`pytest --backend` sets
  both).

## Configs

Every config supports backends by default:

- `supported_backend_devices` maps each supported backend to its concrete device kinds (`gpu` is a
  request, never listed). `BaseConfig` defaults to `{"reference": {"cpu"}}` and `GPUToolConfig` to
  `{"reference": {"cpu", "cuda"}}`. Toolkits with additional backends declare the full table:

  ```python
  supported_backend_devices: ClassVar[BackendDevices] = {
      REFERENCE: {"cpu", "cuda"},
      COLABFOLD: {"cuda", "mps"},
  }
  ```

  The table is frozen at class definition and rejects missing `reference`, unregistered backends,
  empty device sets, or unknown device kinds. Register the backend before defining configs that
  reference it. Tool registration also requires configs listing accelerator kinds to inherit
  `GPUToolConfig`. The JSON schema exports the table sorted, and deployment fingerprints ignore it.
- `backend: str | None` lives on `BaseConfig` (`None` = auto-resolve per call). It is part of the
  cache key so results from different backends never collide. Backends with multiple accelerator
  kinds also include the resolved device kind in the cache key so CUDA and MPS builds don't share
  cached results.
- Every `BaseToolOutput` records the resolved `backend`, including error outputs and iterable cache
  hits.

### Declaring backend support

Three hooks refine what a backend supports beyond `supported_backend_devices`, from most to least
declarative:

1. **Field marker (`backend_incompatible_values`):** maps backend keys to unsupported values of a
   single field:

   ```python
   use_templates: bool = ConfigField(False, ..., backend_incompatible_values={"colabfold": (True,)})
   msa_mode: str = ConfigField("auto", ..., backend_incompatible_values={"colabfold": ("server",)})
   flow: bool = ConfigField(False, ..., backend_incompatible_values={"colabfold:cuda": (True,)})
   ```

   Use a plain backend name when the gap applies to all builds, or `"<backend>:<device kind>"` when
   it only affects one build (e.g. `colabfold:mps` for the Metal build). Markers are exported into
   the field's JSON schema.
2. **Combinations (`backend_incompatible_combinations`):** lists multi-field combinations a backend
   does not support together (matches when every listed field has one of its listed values):

   ```python
   from proto_tools.backends import IncompatibleCombination

   backend_incompatible_combinations = (
       IncompatibleCombination("colabfold", {"mode": ("fast",), "precision": ("bf16",)}),
       IncompatibleCombination("colabfold:mps", {"templates": (True,), "multimer": (True,)}),
   )
   ```

   Requires two or more fields, uses the same key syntax, validates field names at class definition,
   and exports into the config's JSON schema.
3. **`incompatible_backend_reason(backend, device)`:** the base implementation checks markers and
   combinations and returns a formatted reason (e.g. `"templates=True is not implemented for backend
   'colabfold'"`, or `"... on mps"` for build-specific keys). Override it only for rules the
   declarative forms cannot express, such as numeric ranges (`num_recycles > 3`). Always name the
   backend in the returned reason and delegate to `super()`.

**Parity rules:**
- Every setting must mean the same thing across backends. Workers pass each setting explicitly to
  their engine rather than relying on engine defaults. Refuse unsupported settings instead of
  silently ignoring them.
- Only settings that cannot affect outputs (e.g. worker thread count) may use
  `ConfigField(ignored_by=(...))`, which logs a debug message when set on that backend.
- Every backend implementation should prove via tests that: (1) each setting is forwarded to the
  engine (CPU unit test), (2) changing each setting affects outputs (GPU test), and (3) model inputs
  (MSA rows, tokens) match `reference`.
- Document irreducible discrepancies from `reference` in the toolkit's `AGENTS.md` under
  `## Backend Differences` (one line per difference). We verify our wiring, not upstream numerics.
- Defaults must work on every listed backend (`test_backend_markers_never_list_a_default`). When no
  single default works everywhere (e.g. a checkpoint only one backend ships), use
  `ConfigField(default=PerBackend({...}))`. Unset fields pick up the resolved backend's default
  without overriding explicit caller values. `PerBackend` defaults appear in the JSON schema and
  must be noted in `## Backend Differences` (`test_per_backend_defaults_are_listed_as_differences`).

### `GPUToolConfig`

Every `@tool(uses_gpu=True)` config must inherit `GPUToolConfig`, and CPU tools must not (enforced
at registration). `GPUToolConfig` defaults `device` to `"gpu"` (any visible accelerator).

At construction, it rejects explicit device kinds unsupported by the tool's backends (or by the
chosen `backend` if set) without probing host GPUs, so configs can be constructed anywhere; actual
GPU availability is checked at dispatch. Tools that default to another device (e.g. MMseqs2's
`"cpu"`) or require multiple devices (`device_count` -> `"gpux2"`) declare their own `device`
default. If a config inherits `GPUToolConfig` via a mixin/second base, list that base first so
Pydantic picks up `"gpu"` instead of `BaseConfig`'s `"cpu"` (see `ParadeStabilityGradientConfig`).

### Modes that don't use a device

Override `GPUToolConfig.ignores_device()` to return `True` for config modes that never touch a local
accelerator (such as MMseqs2's remote API search). Those calls resolve to `cpu`, skip GPU leasing
and device checks, and omit CPU notices:

```python
def ignores_device(self) -> bool:
    return self.search_mode == "remote"
```

## Resolution

`config.resolve_execution(device, *, cpu_fallback, inputs=None)` returns `Execution(backend, device,
fell_back)`. The `@tool` wrapper runs it once per call before cache lookup and stamps the result on
an internal copy of the config, leaving the caller's config untouched. CPU-only tools always resolve
for `cpu`.

1. **Remote devices** (`"modal"`) use the explicit `backend`, else `PROTO_BACKEND` when the tool
   implements it, else `reference`. The name travels with the config; the remote host holds a
   worker per backend and resolves the device against its own hardware.
2. **Candidate order:** an explicit `backend` is the sole candidate. Otherwise, if `PROTO_BACKEND`
   is set and implemented by the tool, it is tried first (falling back to automatic candidates on
   failure unless `PROTO_BACKEND_STRICT=1`). Automatic candidates are backends whose `preferred_on`
   includes this platform followed by `reference`, with platforms verified here prioritized ahead of
   unverified ones.
3. **Device placement:** each candidate resolves `device` against its `supported_backend_devices`
   row and visible host devices. `"gpu"` picks the first listed kind with visible devices (in
   `ACCELERATOR_KINDS` order, e.g. `gpu:1` → `cuda:1`); concrete kinds must be listed and visible in
   sufficient count.
4. **Acceptance:** the first candidate passing `incompatible_backend_reason`, device placement,
   `hardware_reason`, and `incompatible_input_reason` wins.

When `cpu_fallback=True` (set by the wrapper for non-`gpu_only` GPU tools whose `device` was left
at its default) and no candidate can run on GPU, resolution retries the same candidates on `cpu`
with `fell_back=True`—**except** when the GPU attempt failed due to `IncompatibleInputError` (a
candidate placed a GPU and rejected the inputs), which never falls back to CPU. If the CPU retry
also fails, the CPU refusal is raised with the GPU refusal as its `__cause__`.

### Validating inputs against config (`invalid_input_reason` vs `incompatible_input_reason`)

Two symmetric hooks validate `(inputs, config)` before any batch dispatch or `preprocess`:

1. **`invalid_input_reason(inputs)`** — universal rules depending only on `(inputs, config)`
   regardless of backend or device (e.g. an explicit `model_name="protenix-v2"` exceeding its
   2,560-token cap). Every entry point (`@tool` wrapper and MCP `run_tool`) runs it once via
   `refuse_invalid_inputs` before backend resolution, remote dispatch, or `preprocess`, raising a
   plain `ValueError` (never wrapped in `NoCompatibleBackendError`, never triggering `cpu_fallback`,
   and never setting `not_supported_on` in MCP).
2. **`incompatible_input_reason(inputs, backend, device)`** — backend- or device-specific input
   rules (e.g. ESMFold2's non-canonical residue refusal on `colabfold:mps`, or `ProtenixConfig`'s
   2,560-token cap when `PerBackend` defaults an unset `model_name` to `protenix-v2`). Resolution
   runs it per candidate in step 4: when no backend is named, a refusing candidate is skipped so a
   compatible backend can still serve the call (`NoCompatibleBackendError` only if all candidates
   refuse); an explicit backend raises `IncompatibleInputError`. Neither triggers `cpu_fallback`.

Both hooks return a reason string or `None` and chain to `super()`.

Because remote devices short-circuit resolution at step 1, both remote entry points (the `@tool`
wrapper's remote branch and MCP `run_tool`) call `refuse_incompatible_inputs(config, inputs,
backend, container_device(tool_key, device))` directly so the check sees the device the container
will actually bind. Workers skip both hooks inside `entry_checks_skipped()` (just like outages) so
a deterministic refusal isn't re-raised inside a container and retried.

### Running GPU tools on CPU

A GPU tool runs on `cpu` when requested (`device="cpu"`), unless marked `gpu_only=True` (which
raises `GpuOnlyError` and disables `cpu_fallback`). Override `GPUToolConfig.cpu_warning()` to
customize the once-per-process CPU notice, or return `None` when CPU performance is acceptable
(e.g. IgLM, Cherimoya, small ESM2 checkpoints).

## Folders and environments

Each backend runs from a directory inside the toolkit: `standalone/` for `reference`, and
`standalone_<backend>/` for any backend needing its own worker or environment. A backend without a
`standalone_<backend>/` directory uses `standalone/`. Every backend folder follows the same layout:
a worker script (`inference.py` or `run.py`), an optional `platforms.yaml`, and either its own env
files (`setup.sh`, `python_version.txt`, `requirements.txt`, `env_vars.txt`, …) or a
`shared_env.txt`. See `notes/tool-environments.md`.

| Folder | Instance key & env name | Override env var |
|---|---|---|
| `standalone/` | `<toolkit>` (`<toolkit>_env`) | `PROTO_<TOOLKIT>_STANDALONE_DIR` |
| `standalone_<backend>/` | `<toolkit>__<backend>` (`<toolkit>__<backend>_env`) | `PROTO_<TOOLKIT>__<BACKEND>_STANDALONE_DIR` |

Shared envs keep their own name regardless of folder. Override dirs append `__override_<digest>` and
out-of-tree toolkits append `__ext_<digest>` (backend names cannot contain `__`, so double
underscores never collide).

`ToolInstance` accepts `backend=` (also on `get`, `persist_tool`, `run_in_env`, and
`eject-standalone --backend`). Toolkits with a `standalone_<backend>/` folder keep independent
workers per backend folder, and passing a cached or explicit `instance=` for the wrong backend
raises. All backends share `{PROTO_MODEL_CACHE}/{toolkit}/weights/`; backends with incompatible
weight formats store theirs in a named subfolder (e.g. `{toolkit}/weights/colabfold/`).

## The `colabfold` backend

`colabfold` wraps Sergey Ovchinnikov's native ports: `colabfold-cuda` on NVIDIA GPUs (`cuda`) and
`colabfold-metal` on Apple silicon (`mps`). Both come from pinned `colabfold-binaries` release
tarballs installed by the shared `colabfold` env (`release.json` holds checksums; `setup.sh` picks
`metal` on macOS arm64, `cu128` on `linux-aarch64` and Blackwell GPUs, and `cu126` on other NVIDIA
GPUs). `hardware_reason` rejects GPUs or drivers below the build's floor.

`standalone_colabfold/` workers fold via `standalone_helpers.colabfold`, which keeps one `cf-*`
server process resident per worker and stores all port files under `{toolkit}/weights/colabfold/`
(weights, `ccd/`, Metal's `cache/`, and CUDA's `cuda-cache/`), never under `$HOME`.

## Refusals

All backend refusals are picklable `ValueError` subclasses in `proto_tools.backends` carrying
`tool`, `backend`, and `reason` (formatted as `"<tool>: <reason>"`, with every `reason` naming the
backend):

| Error | When |
|---|---|
| `BackendUnavailableError` | Base class. Tool doesn't implement the backend. |
| `IncompatibleConfigSettingError` | Unsupported config setting(s). `settings` holds the offending values (empty for imperative overrides). |
| `IncompatibleInputError` | Inputs fail `incompatible_input_reason` on this backend/device. |
| `IncompatibleDeviceError` | Backend doesn't support the requested device kind. Carries `device`. |
| `BackendHardwareError` | Host failed `hardware_reason`. |
| `NoVisibleDeviceError` | Backend supports the device kind, but too few devices are visible. Carries `device` and `kinds`. |
| `GpuOnlyError` | A `gpu_only` tool was asked to run on CPU. |
| `NoCompatibleBackendError` | Auto resolution exhausted all candidates. `errors` maps each candidate to its refusal. |

Refusals raised during config validation arrive wrapped in Pydantic's `ValidationError`. Use
`find_backend_error(exc)` to unwrap them (it also walks `__cause__`).

## Adding a backend

1. Register a `BackendSpec` (with `hardware_reason` and `aliases`) in `proto_tools/backends/<name>.py`
   for shared backends or `<toolkit>/_backend.py` for single-toolkit ones, imported by the config.
2. Add the backend and its device kinds to `supported_backend_devices` on each supporting config.
3. Declare unsupported settings with `backend_incompatible_values` and
   `backend_incompatible_combinations`. Put backend/device-specific input rules in
   `incompatible_input_reason` and universal `(inputs, config)` rules in `invalid_input_reason`—never
   inside the tool body.
4. Add `standalone_<backend>/` with the worker, `platforms.yaml`, and either env files or
   `shared_env.txt` (`test_backend_folders.py` rejects folders for unregistered backends). See
   `tools/testing/mock_mps_tool/standalone_mock_metal/` for a minimal example.
