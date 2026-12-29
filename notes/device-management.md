# Device Management Reference

This note covers how `proto_tools` places model workers on GPUs, evicts them
under memory pressure, and moves them between GPU and CPU through `DeviceManager`.
For a walkthrough, see the Device Management guide. This note explains the
implementation.

Source of truth: `proto_tools/utils/device_manager.py`,
`proto_tools/utils/device.py`, and the `to_device()` protocol in
`notes/tool-environments.md`.

## Mental model

Each tool's config carries a `device` field. `DeviceManager` is a process-wide
singleton (`DeviceManager.get_instance()`) that tracks every GPU allocation,
places new workers on free managed GPUs, and evicts the least-recently-used
worker when the pool is full. By default, each GPU holds one worker. Evicted
workers restart the next time they are used.

## Device strings

`device` resolves through `parse_device_string` (`device.py`) into a
`DeviceSpec`. You can request a device in two ways.

- **General**. Name a class and let DeviceManager choose the physical device,
  such as `"cpu"`, `"gpu"` (one GPU), or `"gpux2"` / `"gpux3"` / … (N GPUs). This form is
  preferred because it needs no knowledge of which GPUs are free and triggers eviction
  automatically when they are not.
- **Specific**. Name exact devices, such as `"gpu:0"`, `"gpu:0,1"`, `"cuda:0"` or
  `"cuda:0,cuda:1"`. DeviceManager honors the request and evicts whatever
  occupies the slot if it is taken.

A GPU tool's config inherits `GPUToolConfig` (default `device="gpu"`). See `notes/backends.md` for
how `gpu` resolves and when a GPU tool falls back to CPU.

Calls without a config (`run_in_env`, direct `ToolInstance` runs, or device moves) resolve `"gpu"`
against the accelerator kinds listed for that backend across the toolkit's configs. For example,
`run_in_env("mock_mps_tool", backend="mock_metal", device="gpu")` resolves to `mps`, while
`reference` (CUDA-only) fails on a Mac. A backend with no listed accelerator kinds rejects `"gpu"`.
`DeviceManager` itself accepts any kind since callers pass already-resolved devices.

Device indices are **virtual**: `cuda:N` is the N-th GPU left visible by `CUDA_VISIBLE_DEVICES`,
matching CUDA's own numbering. Pinned workers see only their assigned GPUs renumbered from `cuda:0`;
unpinned workers inherit the parent's `CUDA_VISIBLE_DEVICES` so PyTorch models can move between GPUs
via `.to(device)` without restarting. GPU discovery queries `nvidia-smi`, falling back to the CUDA
driver when `nvidia-smi` is absent (and reading the driver version from the kernel module so tool
environments still install CUDA builds of PyTorch and JAX).

Each accelerator kind in `ACCELERATOR_KINDS` (`cuda`, `mps`) provides an `accelerator_probe(kind)`.
`visible_gpus(kind=None)` returns visible `GPUDevice(kind, index)` entries (CUDA first; Apple
silicon Macs report `mps:0`). Setting `PROTO_HIDDEN_ACCELERATORS` (e.g. `mps` or `cuda,mps`) hides
those kinds from discovery.

`DeviceManager` allocates all kinds uniformly from `visible_gpus(kind)`, leasing `mps:0` one worker
at a time unless `allow_multiple_per_device` is enabled (see
[Multiple workers per device](#multiple-workers-per-device)).

The memory display helpers (`get_gpu_memory_info`, `get_gpu_process_memory`,
`display_gpu_memory_usage`) are intentionally excluded from virtual filtering: they report every
physical accelerator on the machine (matching `nvidia-smi` and Activity Monitor) and ignore
`CUDA_VISIBLE_DEVICES` and `PROTO_HIDDEN_ACCELERATORS`. Allocation logic never reads them.

<img src="../guides/assets/device-management/general-specific.svg" alt="A general request lands on any free managed GPU, while a specific request pins to the named device." width="560">

## The allocation map

DeviceManager holds an allocation per live worker in `_allocations` (keyed by
instance name). Each `DeviceAllocation` records `toolkit`, `device_ids`,
`allocated_at`, `last_used`, an `eviction_callback`, and an `allocation_type`:

- `AllocationType.PERSISTENT`. A long-lived worker. Evictable by LRU.
- `AllocationType.TRANSIENT`. A one-shot lease (see [Leases](#device-leases-for-one-shot-calls)). Non-evictable, auto-released.

A `ToolInstance` owns at most one worker, so each instance holds its own
allocation. Its name is the instance's cache key when it has one (`"esm2"`,
`"esm2_1"`). An uncached instance gets a unique `"<toolkit>#<n>"`: a direct
`ToolInstance(toolkit)`, or a `persist_tool` nested inside one that already holds
the toolkit's default slot. The name is fixed at the instance's first device
request and released under it at shutdown. Two instances never share a name, so a
second same-toolkit worker on a busy GPU is a real conflict and evicts the first
(see [LRU eviction](#lru-eviction)), rather than starting beside it unseen. On an
`Exclusive_Process` GPU that second worker could not create a CUDA context at all.
To reuse a worker, pass the same instance (`instance=`, or its cache key) rather
than creating another.

`get_device_status()` reports the current placement, including `available_devices`,
`allocations` (name → device, ages, type), `offload_strategy`, and
`allow_multiple_per_device`, so you can inspect placement without reading internal state.
For memory per GPU, use the memory display helpers above.

```python
DeviceManager.get_instance().get_device_status()["allocations"]
# {"A": {"device_id": "cuda:0", "last_used": ..., "allocation_type": "persistent"}, ...}
```

## LRU eviction

The managed pool is finite. When every managed GPU is occupied and a new worker
needs to load, DeviceManager sorts the **PERSISTENT** allocations by `last_used`
and evicts the oldest, regardless of which GPU it sits on. Every `run_*` call
refreshes its worker's `last_used`, so "least recently used" tracks actual call
activity, not load order. TRANSIENT leases are never evicted.

<img src="../guides/assets/device-management/lru.svg" alt="With two GPUs and three instances, the least recently used instance is evicted to make room for the third." width="560">

## Eviction strategies (`offload_strategy`)

What eviction *does* to the displaced worker is set by `offload_strategy` (or
`BIO_TOOLS_OFFLOAD_STRATEGY`):

- **RESTART** (default). `_evict_allocation` terminates the worker's
  subprocess and frees its GPU memory. The next call starts a new subprocess
  and loads the model again.
- **CPU**. The worker's weights are moved into system RAM via the tool's
  `to_device()` and the process is kept alive. Promoting it back to GPU is a
  tensor copy, far cheaper than a reload (for ESMFold, ~9 GB, measured ~8 s back
  from CPU versus ~17 s cold).

<img src="../guides/assets/device-management/restart.svg" alt="RESTART eviction fully shuts down the displaced worker so its GPU memory is freed." width="560">

<img src="../guides/assets/device-management/cpu-offload.svg" alt="CPU offload moves the evicted model to system RAM and brings it back quickly when it is reactivated." width="560">

Not every tool can stay resident on a GPU or be offloaded to CPU, and for tools that
cannot, DeviceManager falls back to RESTART regardless of the configured
strategy. The CPU strategy is also auto-escalated to RESTART when any GPU is in
Exclusive_Process compute mode (a cuda mode, read from the probe's `exclusive_mode`; mps has none), because an evicted subprocess retains its CUDA
context and would block other processes even after offloading to CPU. Physical
movement of loaded weights is the **`to_device()` protocol**
documented in `notes/tool-environments.md`, and the move is bounded by
`DEVICE_MOVE_TIMEOUT` (200 s).

## Managed devices

By default the pool is every visible GPU of every kind. Narrow it with
`BIO_TOOLS_MANAGED_DEVICES` (set before any tool runs) or
`configure(managed_devices=[...])` at runtime. Entries are `kind:N`, and a bare `N` means `cuda:N`. General requests then land only
on managed GPUs. Unmanaged cards are never touched by DeviceManager and stay
free for other work on the machine.

<img src="../guides/assets/device-management/managed.svg" alt="A managed pool restricts general requests to the listed GPUs and leaves the rest free for other work." width="560">

## Multiple workers per device

The default is one worker per GPU. With `allow_multiple_per_device=True` (or
`BIO_TOOLS_ALLOW_MULTI_DEVICE=true`), new allocations prefer free GPUs and then
pack onto the least-loaded cards instead of triggering eviction, so several
workers can share a card. The same setting shares `mps:0`.

<img src="../guides/assets/device-management/packing.svg" alt="Four instances packed across two GPUs, two per card." width="560">

DeviceManager does not track model sizes or estimate memory, so ensuring the packed
models fit is the caller's responsibility, and overcommitting raises an
out-of-memory error.

## Device leases for one-shot calls

One-shot dispatch (`ToolInstance._oneshot`, the non-persistent default) does not
register a long-lived worker. Instead it takes a **TRANSIENT lease**
(`DeviceManager.lease(...)`) for the duration of the call so that concurrent
one-shot calls do not use the same GPU. Leases are non-evictable and
auto-released when the call returns, so they never participate in LRU.

## Explicit requests are always honored

A specific `device=` request always wins. If the named GPU is occupied,
DeviceManager evicts to make room (and logs that it did) rather than redirecting
the request elsewhere. This is what makes specific requests suitable for
benchmarking and reproducing a fixed placement.

## Configuration reference

| Variable | Programmatic | Values |
|---|---|---|
| `BIO_TOOLS_MANAGED_DEVICES` | `managed_devices=[...]` | logical device IDs (`"cuda:0,cuda:1"`, `"mps:0"`; a bare `"0"` is cuda) |
| `BIO_TOOLS_OFFLOAD_STRATEGY` | `offload_strategy=OffloadStrategy.{RESTART,CPU}` | `"restart"` / `"cpu"` |
| `BIO_TOOLS_ALLOW_MULTI_DEVICE` | `allow_multiple_per_device=` | `"true"` / `"false"` |

```python
from proto_tools.utils.device_manager import DeviceManager, OffloadStrategy

DeviceManager.get_instance().configure(
    managed_devices=["cuda:0", "cuda:1"],
    offload_strategy=OffloadStrategy.CPU,
    allow_multiple_per_device=False,
)
```

Environment variables are read once at startup, while `configure(...)` applies at
runtime. `DeviceManager.reset_instance()` clears all state (used between
independent examples and in tests).

## Authoring tools for device management

- Implement `to_device(device)` on the model wrapper in `standalone/inference.py`
  (or `run.py`) so the tool can be CPU-offloaded. See `notes/tool-environments.md`.
  Without it, the tool falls back to RESTART.
- Mark a tool `gpu_only=True` when it cannot run on CPU. LRU eviction then
  restarts it instead of offloading, and direct `device="cpu"` is rejected.
- Land on the leased GPU. An unpinned worker sees every GPU, and anything that
  picks "the GPU" itself lands on GPU 0. Route a PyTorch tool through the
  leased `device` string:
  - pass it explicitly (`.to(device)`, `map_location`, Lightning `devices=[index]`).
  - call `set_current_cuda_device(device)` from `standalone_helpers` before
    anything touches CUDA, so `.cuda()`, a bare `"cuda"`,
    `torch.cuda.current_device()`, Triton launches and `empty_cache()` follow it.
    It raises for a non-CUDA device, so check `device_kind(device) == "cuda"`
    before the call.
  - `move_model_to_device` does this on every move to a CUDA device.

  A literal `"cuda:0"` in upstream code is not covered. Patch that call in the
  worker, as Caliby's checkpoint `map_location` and Protenix's
  `DIST_WRAPPER.local_rank` are.
- Mark a tool `pin_visible_devices=True` when it cannot be routed. JAX and
  TensorFlow initialize every visible GPU, and TensorFlow cannot change its
  visible devices after start-up. The worker is then spawned with
  `CUDA_VISIBLE_DEVICES` restricted to its assigned physical GPU(s), which it
  addresses as local `cuda:0..N-1`, and it **respawns** on a device change
  instead of moving in-process. Such tools do not implement `to_device()`. The
  user-facing `device=` selection is unchanged and logical-to-physical mapping stays internal.
  Pinning applies each kind's `pin_env`; `mps` has none, so MPS workers are never pinned. A pinned
  CPU worker receives every kind's `hide_env` (setting `PROTO_HIDDEN_ACCELERATORS` for `mps`).
  Because no environment variable hides Apple GPUs from PyTorch itself, PyTorch inside that worker
  still sees MPS as available—the hide only affects proto-tools' own queries.
- On an **Exclusive_Process** host, every GPU tool's worker is pinned
  (`DeviceManager.pins_gpu_workers`), whatever its registration says. A CUDA
  context lives until its process exits, so a worker that moved between GPUs
  in-process would keep holding the old GPU, which then refuses every other
  process. This applies to one-shot calls and ToolPool partitions as well as
  persistent workers. Tests turn it off with the private
  `DeviceManager.get_instance()._auto_pin_exclusive = False` to exercise routing
  on such a node.
- `tests/tool_infra_tests/test_device_manager/test_gpu_lifecycle.py`
  (`--with-slow --with-ext`, 2 GPUs for the move) runs every GPU toolkit through one worker:
  - it leases `cuda:1` and fails if any process opens a context on another GPU.
  - it moves the tool to `cuda:0` and checks the next run follows.
  - a mock tool evicts it, and it must run on a GPU again.

  Auto-pinning on real GPUs is covered by the spec-pinned toolkits there and by
  `test_auto_pin.py`.

  Run it when changing a GPU tool's device handling or bumping its env, since
  CI has no GPUs.
- Set `device_count` on the `@tool` registration so allocation requests are
  validated (under-allocation errors, over-allocation warns).

For how persistence and pooling drive these allocations, see
`notes/tool-persistence.md`.
