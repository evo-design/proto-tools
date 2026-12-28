# Execution Backends

A backend is an engine a tool runs on. Every tool runs on `reference`, its upstream
implementation. A toolkit can implement others, such as a faster native engine for the same model.
This note covers how a config names its backends, says what each one supports, how a call picks
one, and where each backend's worker and environment live.

Code: `proto_tools/backends/` (registry, errors), `proto_tools/utils/base_config.py` (config
layer), the backend step in `ToolRegistry`'s wrapper, and `ToolInstance` (folders, envs, workers).

## The registry

`BackendSpec` describes one backend:

| Field | Meaning |
|---|---|
| `name` | Identifier used in `config.backend` and `PROTO_BACKEND`. A lowercase identifier without `__`, other than `helpers`. |
| `hardware_reason(device)` | Why this machine cannot run it on `device`, or None. Checks the machine itself, such as a driver or GPU architecture. Device kind is checked separately. |
| `preferred_on` | Platform keys (`platform_key()`, e.g. `darwin-arm64`) where an unset backend tries this one before `reference`. |
| `aliases` | Other names accepted for it wherever a backend is named, e.g. `colabfold-metal` for `colabfold_metal`. Lowercase, hyphens allowed. |

`register_backend(spec)` adds one and `get_backend(name)` returns it. Registering the same spec
again is a no-op, and a different spec under a taken name raises. `reference` is registered with no
hardware requirement. Which devices a backend runs on is a property of each tool, so it lives on
the config.

A backend that several toolkits implement is defined once in `proto_tools/backends/<name>.py`, and
a backend only one toolkit implements in that toolkit's `_backend.py`. Either way its aliases sit on
its spec, so every toolkit that implements it accepts them. An alias names one backend everywhere:
`register_backend` refuses an alias that is already a backend's name or alias, and a name that is
already an alias.

A backend name is valid for a tool only when the tool implements it, by name or alias. An alias is
stored as the backend's name, in `config.backend` and wherever an instance records its backend.
Anything else fails: `"<tool>: invalid backend 'mock_metla'; valid backends: reference, mock_metal
(aliases: mock-metal)"`. That holds for `config.backend` and for the toolkit entry points
`ToolInstance`, `get`, `persist_tool`, `run_in_env` and `eject-standalone --backend`, which accept
the backends any of the toolkit's tools implements. The schema's `backend` choices list the aliases
after the names.

`PROTO_BACKEND` is looser, since it applies to every tool in the process. A name that is neither a
backend nor an alias raises. A tool that does not implement the named backend logs a warning and
resolves its backend automatically (step 2 of resolution below). So `PROTO_BACKEND=mock-metal`
runs `mock_metal` in every tool that implements it and leaves the others on their own choice.
`PROTO_BACKEND_STRICT=1` makes a refused `PROTO_BACKEND` raise its refusal instead of resolving
another backend; `pytest --backend` sets both.
Since an alias names one backend, one alias cannot stand for different backends on different
platforms.

## Configs

Every config has backends; nothing opts in.

- `supported_backend_devices` maps each backend the tool implements to the concrete device kinds
  it runs on there. `gpu` is a request, never listed. `BaseConfig` has `{"reference": {"cpu"}}`
  and `GPUToolConfig` has `{"reference": {"cpu", "cuda"}}`. A toolkit with another backend
  declares the whole table:

  ```python
  supported_backend_devices: ClassVar[BackendDevices] = {
      REFERENCE: {"cpu", "cuda"},
      COLABFOLD: {"cuda", "mps"},
  }
  ```

  The class freezes it when it is defined, and raises `TypeError` for a table without
  `reference`, an unregistered backend, an empty set, or an unknown kind. Register the backend
  before the class that lists it. Registration also refuses a table that lists an accelerator
  kind on a config that does not inherit `GPUToolConfig`. The JSON schema exports the table
  sorted, and the deployment fingerprint ignores it.
- `backend: str | None` is a field on `BaseConfig`. `None` resolves per call. It is part of the
  cache key, so results from different backends never share an entry. A backend that lists more
  than one accelerator kind also keys the resolved device kind, so its cuda and mps builds never
  share one either. The JSON schema lists the
  table's keys as its choices.
- Every output records the backend that produced it in `BaseToolOutput.backend`. Error outputs
  and iterable cache hits record it too.

### What a backend supports

The table says which devices each backend takes. Three hooks refine it, from most to least
declarative:

1. **Field marker.** `ConfigField(backend_incompatible_values=...)` maps each backend with a
   conflict to the values of the field it does not implement:

   ```python
   use_templates: bool = ConfigField(False, ..., backend_incompatible_values={"colabfold": (True,)})
   msa_mode: str = ConfigField("auto", ..., backend_incompatible_values={"colabfold": ("server",)})
   flow: bool = ConfigField(False, ..., backend_incompatible_values={"colabfold:cuda": (True,)})
   ```

   A key is a backend name, or `"<backend>:<device kind>"` for a value only one build lacks (the
   device kind identifies the build, e.g. `mps` is colabfold's Metal build). A backend name
   applies to every build, so list a gap all builds share once, under the plain name. It is
   copied into the field's JSON schema, so UIs and docs can show per-backend support.
2. **Combinations.** `backend_incompatible_combinations` lists field values a backend does not
   implement together. One matches when every listed field holds one of its listed values:

   ```python
   from proto_tools.backends import IncompatibleCombination

   backend_incompatible_combinations = (
       IncompatibleCombination("colabfold", {"mode": ("fast",), "precision": ("bf16",)}),
       IncompatibleCombination("colabfold:mps", {"templates": (True,), "multimer": (True,)}),
   )
   ```

   It takes two or more fields (one field takes the marker), keys like the marker, and is copied
   into the config's JSON schema. A misspelled field is rejected when the class is defined.
3. **`incompatible_backend_reason(backend, device)`.** The base reads the markers and
   combinations and returns, for the first conflict, a reason naming the settings and backend:
   `"templates=True is not implemented for backend 'colabfold'"`, with `" on mps"` for a
   build-specific key. Override it only for a rule the declarative forms cannot list, such as a
   range (`num_recycles > 3`). Phrase the reason the same way, naming the backend, and fall back to
   `super()`.

A setting controls the same thing on every backend. A backend's worker passes each setting to its
engine explicitly and never leaves it to the engine's own default, which may differ from the
reference's. A setting the backend cannot give the reference's meaning is refused with a marker,
never ignored.

The one exception is a setting that cannot change the result, such as a worker count. A backend
with nothing for it to control lists itself in the field's `ConfigField(ignored_by=(...))`, and a
call that sets the field and runs on that backend logs a debug message. Never use it for a setting that
affects the output.

Every backend implementation proves three things with tests, and records what is left:

- **Each setting is set.** A CPU test asserts what the worker hands its engine for each config value.
- **Each setting is used.** A GPU test changes one setting at a time and asserts the output changes.
  An engine may ignore a flag it does not know without an error.
- **The inputs match.** Where the engine builds its own model inputs (MSA rows, tokens), a test
  compares them with the reference's for the same call.

A difference from the reference that we cannot remove is a known discrepancy. List it in the
toolkit's `AGENTS.md` under `## Backend Differences`, one line each, with how it was seen.
We check that our side is wired correctly. We do not investigate why the engine's own numerics
differ.

Neither a marker nor a combination may refuse the defaults
(`test_backend_markers_never_list_a_default`): a default config runs on every backend in
the table, so a backend that cannot run the defaults is left out of the table instead.

A default is the same on every backend. The rare exception is a field where no one value runs
everywhere, such as a checkpoint one backend does not have. Give it
`ConfigField(default=PerBackend({...}))`. An unset field takes the default of the backend the
call resolves to, and a value the caller sets is never replaced. The defaults are exported in the
field's JSON schema, and the toolkit's `## Backend Differences` must name the field (`test_per_backend_defaults_are_listed_as_differences`). The marker test judges each
backend by its own default.

### `GPUToolConfig`

Every `@tool(uses_gpu=True)` config inherits `GPUToolConfig`, and every CPU tool's config does
not; registration refuses either mismatch.
It defaults `device` to `"gpu"`, a request for any GPU. At construction it refuses an explicit
device of a kind no backend of the tool runs on (only the chosen backend when `backend` is set), so
`device="cpu"` with a backend that has no CPU build fails before dispatch. Construction never probes
the GPUs, so a config builds on any machine; the GPUs are checked when the call runs. A tool that
defaults to another device (MMseqs2's `"cpu"`) keeps its own `device` field. A tool whose `device_count`
needs more than one device declares a default of that many (`"gpux2"`), so its own default can
run; one that only can use several (`"1-2"`) keeps the one-device default.

A class that inherits `GPUToolConfig` through a second base must list that base first or keep its
own `device` field: pydantic takes an inherited field from the first base that has it, and every
config inherits `BaseConfig`'s `"cpu"` default (see `ParadeStabilityGradientConfig`).

### Settings that never touch the device

`GPUToolConfig.ignores_device()` returns True for a mode that never uses the local accelerator,
such as MMseqs2's remote search. Such a call resolves for cpu, leases no GPU, skips the device
checks, and logs no cpu notice:

```python
def ignores_device(self) -> bool:
    return self.search_mode == "remote"
```

## Resolution

`config.resolve_execution(device, *, cpu_fallback)` returns an `Execution(backend, device,
fell_back)`. The wrapper calls it once per call,
before any cache key, and stamps the result on its copy of the config, so the caller's config keeps
`backend=None`. A tool without a GPU resolves for `cpu` whatever its device says.

1. A remote device (`"modal"`) runs the explicit `backend`, or `reference` when it is unset.
2. An explicit `backend` is the only candidate. An unset `backend` takes `PROTO_BACKEND` when the
   tool has that backend, as if it were set (an unregistered name raises). If the tool lacks it, or
   it cannot run the call, a warning says why and resolution continues as if it were unset (with
   `PROTO_BACKEND_STRICT=1`, a call it cannot run raises its refusal instead): the
   candidates are backends in the table whose `preferred_on` holds this platform, then `reference`,
   with those verified on this platform first. `PROTO_BACKEND` is read per call and never written
   to the config.
3. Each candidate places the device against its own table row and the devices visible here. A
   `gpu` form takes the first listed kind with a visible device, in `ACCELERATOR_KINDS` order
   (`gpu:1` becomes `cuda:1`). A concrete kind must be listed and have enough visible devices.
4. The first candidate whose settings pass `incompatible_backend_reason`, whose device places,
   whose `hardware_reason` is None, and whose `incompatible_input_reason` accepts the call's inputs
   wins. The returned device is the placed one.

With `cpu_fallback=True` and no candidate placing the device, the candidates run again on `cpu`
and the result has `fell_back=True` — unless the GPU attempt failed due to an
`IncompatibleInputError` (a candidate placed a GPU and refused the inputs), which is never
retried on `cpu`. The wrapper sets `cpu_fallback=True` for a GPU tool left on its default
device. If cpu fails too, the cpu refusal is raised from the original one.

### Validating inputs against config (`invalid_input_reason` vs `incompatible_input_reason`)

Two symmetric hooks validate `(inputs, config)` before any of the batch is dispatched or
preprocessed, depending on whether the rule depends on the backend/device:

1. **`invalid_input_reason(inputs)`** — universal call-level rules that depend only on `(inputs,
   config)` regardless of backend or device (such as an explicit `model_name="protenix-v2"`
   exceeding its 2,560-token cap). Every entry point (`@tool` wrapper and MCP `run_tool`) calls it
   once via `refuse_invalid_inputs` before backend resolution, remote dispatch, or `preprocess`,
   and raises a plain `ValueError` (never wrapped in `NoCompatibleBackendError`, never triggering
   `cpu_fallback`, and never carrying `not_supported_on` in MCP).
2. **`incompatible_input_reason(inputs, backend, device)`** — backend- or device-specific rules
   whose subject is in the inputs rather than the settings (such as a residue one build tokenises
   wrongly, or a `PerBackend` default checkpoint's token cap). On a local call resolution asks it
   as step 4 above, which means a refusal only passes that candidate over: a call with no explicit
   backend falls through to a sister backend that can run it, and reaches `NoCompatibleBackendError`
   only when every candidate refuses. An explicit backend raises `IncompatibleInputError`. Neither
   triggers `cpu_fallback`.

Both return a reason or None, and an override chains to `super()` when it has no objection.

A remote device short-circuits resolution at step 1, so the two remote entry points (the wrapper's
remote branch and the MCP's `run_tool`) call `refuse_incompatible_inputs(config, inputs, backend,
device)` themselves, with `container_device(tool_key, device)` as the device, since that is the
device the container will really bind. A worker does not repeat either check: it runs inside
`entry_checks_skipped`, as it does for declared outages, because a deterministic refusal raised
there would come back as an opaque exception and be retried.

### Running a GPU tool on cpu

A GPU tool runs on cpu when asked (`device="cpu"`), except a `gpu_only` tool, which raises
`GpuOnlyError`. A call left on the default falls back to cpu as above, while an explicit device
fails before any work starts. A `gpu_only` tool never falls back: its default device raises the
backends' own refusal.

`GPUToolConfig.cpu_warning()` returns the advice logged for a cpu run, or None where cpu is
reasonable (IgLM, Cherimoya, small ESM2 checkpoints). Each message is logged once per process.

## Folders and environments

Each backend of a toolkit runs from a folder in the toolkit directory. `reference` runs from
`standalone/`. Another backend runs from `standalone_<backend>/` when the toolkit has one, and from
`standalone/` otherwise, with the reference worker and env. Every folder works the same way. It holds the backend's worker script (`inference.py` or `run.py`) and its own
`platforms.yaml`. It either defines its own environment (`setup.sh`, `python_version.txt`,
`requirements.txt`, `env_vars.txt`, ...) or holds `shared_env.txt` naming a shared env. See
`notes/tool-environments.md` for the contract.

Names follow the folder:

| Folder | Instance key and own env | Override variable |
|---|---|---|
| `standalone/` | `<toolkit>` (`<toolkit>_env`) | `PROTO_<TOOLKIT>_STANDALONE_DIR` |
| `standalone_<backend>/` | `<toolkit>__<backend>` (`<toolkit>__<backend>_env`) | `PROTO_<TOOLKIT>__<BACKEND>_STANDALONE_DIR` |

A shared env keeps the shared env's own name, whichever folder names it. An override builds as
`<name>__override_<digest>`, and an out-of-tree toolkit appends `__ext_<digest>`, so
`<toolkit>__<backend>__ext_<digest>`. The double underscore cannot collide with an underscore in a
toolkit or backend name, because backend names never contain `__`.

`ToolInstance` takes the backend (`ToolInstance(toolkit, backend=...)`, also on `get`,
`persist_tool` and `run_in_env`). A backend without its own folder gives the reference instance,
under the same key. So a toolkit with a `standalone_<backend>/` keeps one worker per folder alive at
once, and switching backends is a config change. `dispatch` reads the backend from
`config.backend`, which the wrapper resolves before the tool runs. The pool names its workers per
folder, and DeviceManager records each worker under its instance's key. An instance passed with
`instance=`, or cached under the name given to `get(instance_name=...)`, must run the call's
backend, or the call raises.

`eject-standalone <toolkit> --backend <backend>` copies a backend's folder for an override.

Every backend of a toolkit keeps its weights in the toolkit's folder,
`{PROTO_MODEL_CACHE}/{toolkit}/weights/`. A backend that cannot read the reference's files keeps
its own copy in a subfolder named after it, such as `{toolkit}/weights/colabfold/`.

## The colabfold backend

`colabfold` runs Sergey Ovchinnikov's native ports: colabfold-cuda on NVIDIA GPUs (`cuda`) and
colabfold-metal on Apple silicon (`mps`). It is one backend with two builds. Both come from pinned
release tarballs of colabfold-binaries, which the shared `colabfold` env installs. Its `release.json`
names the release and each tarball's checksum, and `setup.sh` picks the build for the machine: Metal
on a Mac, `cu128` on `linux-aarch64` and on Blackwell GPUs, and `cu126` on other NVIDIA GPUs.
`hardware_reason` refuses a GPU below its platform's compute capability floor, or a driver below its
build's floor.

A toolkit's `standalone_colabfold/` worker folds through `standalone_helpers.colabfold`. The helper
keeps one `cf-*` server resident a worker, with the model loaded. It keeps every file the ports
write in `{toolkit}/weights/colabfold/`: the weights, the CCD components (`ccd/`), Metal's kernel
cache (`cache/`) and the CUDA driver's JIT cache (`cuda-cache/`). Nothing goes under `$HOME`.

## Refusals

Every refusal is a typed `ValueError` from `proto_tools.backends`:

| Error | When |
|---|---|
| `BackendUnavailableError` | Base class. The tool does not implement the backend, or a remote call names a non-reference one. |
| `IncompatibleConfigSettingError` | Settings the backend does not implement. `settings` holds the refused field values (one for a marker, several for a combination, none for an override). |
| `IncompatibleInputError` | The call's inputs carry something the backend does not implement on this device, per `incompatible_input_reason`. |
| `IncompatibleDeviceError` | The backend does not run on the device's kind. Carries `device`. |
| `BackendHardwareError` | `hardware_reason` refused this machine. |
| `NoVisibleDeviceError` | The backend lists the device's kind, but too few of those devices are visible here. Carries `device` and `kinds`. |
| `GpuOnlyError` | A `gpu_only` tool was asked for cpu. |
| `NoCompatibleBackendError` | Auto resolution ran out of candidates. `errors` maps each candidate to its refusal. |

All of them carry `tool`, `backend` and `reason`, and survive pickling. Every `reason` names its
backend, and the message is `"<tool>: <reason>"`. A refusal raised while a
config is built arrives wrapped in a pydantic `ValidationError`; `find_backend_error(exc)` finds it
either way, and also along `__cause__`. A test suite run over each backend can turn a hit into a
skip.

## Adding a backend

1. Register a `BackendSpec`, with a `hardware_reason` for any machine requirement beyond the
   device kind and any `aliases`, in a module the config imports: `proto_tools/backends/<name>.py`
   for a backend several toolkits share, or the toolkit's `_backend.py`.
2. Add it, with the device kinds it runs on, to the `supported_backend_devices` of each config
   that implements it.
3. Mark the values it does not implement with `backend_incompatible_values`, and list values it
   does not implement together in `backend_incompatible_combinations`. A backend- or device-specific
   rule about the inputs rather than the settings goes in `incompatible_input_reason` (and a
   universal `(inputs, config)` rule goes in `invalid_input_reason`), never in the tool body, so
   the whole call is refused before any of the batch is dispatched.
4. Give each toolkit that implements it a `standalone_<backend>/` folder with its worker, its
   `platforms.yaml`, and its own env or a `shared_env.txt`. A toolkit that leaves the folder out runs
   the backend from `standalone/`. `test_backend_folders.py` refuses a folder named for no
   registered backend. The mock MPS toolkit's `standalone_mock_metal/` is a small example.
