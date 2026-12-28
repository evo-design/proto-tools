# Execution Backends

A backend is an engine a tool runs on. Every tool runs on `reference`, its upstream
implementation. A toolkit can implement others, such as a faster native engine for the same model.
This note covers the config layer: how a config names its backends, says what each one supports,
and how a call picks one. Routing a call to a non-reference backend's own environment is not built
yet; today every backend runs the toolkit's `standalone/` worker.

Code: `proto_tools/backends/` (registry, errors), `proto_tools/utils/base_config.py` (config
layer), and the backend step in `ToolRegistry`'s wrapper.

## The registry

`BackendSpec` describes one backend:

| Field | Meaning |
|---|---|
| `name` | Identifier used in `config.backend` and `PROTO_BACKEND`. A lowercase identifier. |
| `supported_devices` | Concrete device kinds it runs on, e.g. `{"cpu", "cuda"}`. `gpu` is a request, never listed here. |
| `hardware_reason(device)` | Why this machine cannot run it on `device`, or None. Checks the machine itself, such as a driver or GPU architecture. Device kind is checked separately. |
| `preferred_on` | Platform keys (`platform_key()`, e.g. `darwin-arm64`) where an unset backend tries this one before `reference`. |

`register_backend(spec)` adds one and `get_backend(name)` returns it. `reference` is registered
with `supported_devices={"cpu", "cuda"}` and no hardware requirement.

## Configs

Every config has backends; nothing opts in.

- `available_backends: ClassVar[tuple[str, ...]] = ("reference",)`. A toolkit that implements
  another backend lists it: `available_backends = ("reference", "localfold")`.
- `backend: str | None` is a field on `BaseConfig`. `None` resolves per call. It is part of the
  cache key, so results from different backends never share an entry. The JSON schema lists
  `available_backends` as its choices.
- Every output records the backend that produced it in `BaseToolOutput.backend`. Error outputs
  and iterable cache hits record it too.

### What a backend supports

Four hooks, from most to least declarative:

1. **Devices.** `backend_supported_devices(backend)` returns the device kinds this tool runs on with that
   backend. It defaults to the backend's `supported_devices`. Override it where this tool's
   implementation runs on fewer kinds.
2. **Field marker.** `ConfigField(backend_incompatible_values=...)` maps each backend with a
   conflict to the values of the field it does not implement:

   ```python
   use_templates: bool = ConfigField(False, ..., backend_incompatible_values={"localfold": (True,)})
   msa_mode: str = ConfigField("auto", ..., backend_incompatible_values={"localfold": ("server",)})
   flow: bool = ConfigField(False, ..., backend_incompatible_values={"localfold:cuda": (True,)})
   ```

   A key is a backend name, or `"<backend>:<device kind>"` for a value only one build lacks (the
   device kind identifies the build, e.g. `mps` is LocalFold's Metal build). It is copied into the
   field's JSON schema, so UIs and docs can show per-backend support.
3. **Combinations.** `backend_incompatible_combinations` lists field values a backend does not
   implement together. One matches when every listed field holds one of its listed values:

   ```python
   from proto_tools.backends import IncompatibleCombination

   backend_incompatible_combinations = (
       IncompatibleCombination("localfold", {"mode": ("fast",), "precision": ("bf16",)}),
       IncompatibleCombination("localfold:mps", {"templates": (True,), "multimer": (True,)}),
   )
   ```

   It takes two or more fields (one field takes the marker), keys like the marker, and is copied
   into the config's JSON schema. A misspelled field is rejected when the class is defined.
4. **`incompatible_backend_reason(backend, device)`.** The base reads the markers and
   combinations and returns, for the first conflict, a reason naming the settings and backend:
   `"templates=True is not implemented for backend 'localfold'"`, with `" on mps"` for a
   build-specific key. Override it only for a rule the declarative forms cannot list, such as a
   range (`num_recycles > 3`). Phrase the reason the same way, naming the backend, and fall back to
   `super()`.

Neither a marker nor a combination may refuse the defaults
(`test_backend_markers_never_list_a_default`): a default config runs on every backend in
`available_backends`, so a backend that cannot run the defaults is left out of `available_backends` instead.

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

## Resolution

`config.resolve_execution(device)` returns `(backend, device)`. The wrapper calls it once per call,
before any cache key, and stamps the result on its copy of the config, so the caller's config keeps
`backend=None`. A tool without a GPU resolves for `cpu` whatever its device says.

1. A remote device (`"modal"`) runs `reference`. An explicit non-reference backend on a remote
   device is refused, because no backend but `reference` is deployed.
2. An explicit `backend` is the only candidate. Otherwise the candidates are `PROTO_BACKEND`
   (an unregistered name raises), then backends whose `preferred_on` holds this platform, then
   `reference`. Candidates the tool does not implement are passed over.
3. The first candidate whose settings pass `incompatible_backend_reason`, whose
   `backend_supported_devices` include the device's kind, and whose `hardware_reason` is None wins.

A local `gpu` request resolves first to this machine's GPUs (`gpu:1` becomes `cuda:1`), so the
steps above see the concrete kind. The returned device is the resolved one.

### Running a GPU tool on cpu

A GPU tool runs on cpu when asked (`device="cpu"`), except a `gpu_only` tool. When a call finds
no GPU, a config left on the default `gpu` runs on cpu, while an explicit `gpu` form fails before
any work starts.

`GPUToolConfig.cpu_warning()` returns the advice logged for a cpu run, or None where cpu is
reasonable (IgLM, Cherimoya, small ESM2 checkpoints). Each message is logged once per process.

## Refusals

Every refusal is a typed `ValueError` from `proto_tools.backends`:

| Error | When |
|---|---|
| `BackendUnavailableError` | Base class. The tool does not implement the backend, or a remote call names a non-reference one. |
| `IncompatibleConfigSettingError` | Settings the backend does not implement. `settings` holds the refused field values (one for a marker, several for a combination, none for an override). |
| `IncompatibleDeviceError` | The backend does not run on the device's kind. Carries `device`. |
| `BackendHardwareError` | `hardware_reason` refused this machine. |
| `NoCompatibleBackendError` | Auto resolution ran out of candidates. `errors` maps each candidate to its refusal. |

All of them carry `tool`, `backend` and `reason`, and survive pickling. Every `reason` names its
backend, and the message is `"<tool>: <reason>"`. A refusal raised while a
config is built arrives wrapped in a pydantic `ValidationError`; `find_backend_error(exc)` finds it
either way, and also along `__cause__`. A test suite run over each backend can turn a hit into a
skip.

## Adding a backend

1. Register a `BackendSpec` with its `supported_devices`, and a `hardware_reason` for any machine
   requirement beyond the device kind.
2. List it in the `available_backends` of each config that implements it.
3. Mark the values it does not implement with `backend_incompatible_values`, list values it does
   not implement together in `backend_incompatible_combinations`, and override `backend_supported_devices`
   where the tool runs on fewer kinds than the backend.
