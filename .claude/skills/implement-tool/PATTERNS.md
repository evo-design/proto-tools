# implement-tool: Implementation Patterns

Reference file for the `implement-tool` skill. Patterns are tagged with which subagent or phase consumes them.

**Placeholder glossary** (see SKILL.md for full definitions):

- `{toolkit}` — snake_case directory name (e.g., `evo2`, `pyrosetta`). **Strict** — drives the directory path and dispatch identifier.
- `{tool_key}` — kebab-case registration key (e.g., `evo2-sample`). **Strict** — passed to `@tool(key=...)`.
- `{tool_key_snake}` — snake_case form of `{tool_key}` (e.g., `evo2_sample`). **Strict** — the core tool file name, the `run_*` function, and the test file.
- `{ToolName}` — PascalCase class-name prefix for this tool's `Input` / `Config` / `Output` (e.g., `Evo2Sample`, `ESMFoldPrediction`). **Developer's choice** — typically the PascalCase of `{tool_key}`, but pick whatever reads cleanly as long as it's specific to this tool.
- `{tool_display_name}` — human-readable label (e.g., `"Evo 2"`).

---

## Standalone CPU Tool (ToolInstance) — [Subagent 1: Standalone + Phase 2: Contract]

**Main tool file** (Phase 2 — Contract) — calls ToolInstance with `run.py`:
```python
from proto_tools.utils.tool_instance import ToolInstance

def run_{tool_key_snake}(inputs: {ToolName}Input, config: {ToolName}Config) -> {ToolName}Output:
    logger.debug("Using local venv for {toolkit} operation")

    input_data = {
        "operation": "{operation_name}",
        "sequences": inputs.sequences,
        "param1": config.param1,
        "device": config.device,
    }

    output_data = ToolInstance.dispatch(
        "{toolkit}",
        input_data,
        script_path=Path(__file__).parent / "standalone" / "run.py",
        config=config,
    )

    return ToolOutput(
        results=output_data["results"],
        metadata={"param1": config.param1},
    )
```

**standalone/run.py** (Subagent 1) — JSON I/O entry point:
```python
"""
{tool_display_name} standalone runner for ToolInstance venv execution.
Usage (called by ToolInstance, not directly):
    python run.py <input.json> <output.json>  # CPU tools
    python inference.py <input.json> <output.json>  # AI model tools
"""

import json
import sys


def run_operation(input_data: dict) -> dict:
    """Run the main operation. Returns JSON-serializable dict."""
    import some_library

    results = some_library.run(input_data["sequences"], param=input_data["param1"])
    return {"results": results}


# ---------------------------------------------------------------------------
# Device management protocol (required by DeviceManager)
# ---------------------------------------------------------------------------
def to_device(device: str) -> dict:
    """Passthrough for CPU tool — no persistent model to move."""
    return {"success": True, "device": device, "note": "CPU tool, auto-unloads"}


def get_memory_stats() -> dict:
    """CPU tool — no GPU memory to report."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <input.json> <output.json>", file=sys.stderr)
        sys.exit(1)

    input_json_path = sys.argv[1]
    output_json_path = sys.argv[2]

    with open(input_json_path, "r") as f:
        input_data = json.load(f)

    operation = input_data["operation"]

    if operation == "operation_name":
        output_data = run_operation(input_data)
    else:
        raise ValueError(f"Unknown operation: {operation}")

    with open(output_json_path, "w") as f:
        json.dump(output_data, f)
```

**standalone/setup.sh** (Subagent 1) — sources `standalone_helpers.sh` (resolved off `PATH`) for shared functions. The tool env already has `uv` (pinned by `UV_VERSION` in `tool_instance.py`), so use `uv pip install` directly and never install uv:
```bash
#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

uv pip install -r requirements.txt

echo "Setup complete!"
```

**standalone/setup.sh with weight download** (Subagent 1) — for tools that download model weights. See `tools/inverse_folding/fampnn/standalone/setup.sh`:
```bash
#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

uv pip install -r requirements.txt

# Resolve the toolkit's weights folder ({PROTO_MODEL_CACHE}/{toolkit}/weights by default)
proto_resolve_weights_dir {toolkit}

# Downloads once, verifies the checksum, retries transient failures
proto_download_verified "https://example.com/model.pt" "$WEIGHTS_DIR/model.pt" "$MODEL_SHA256"

echo "Setup complete!"
```

Every download a toolkit makes must land in its own `proto_model_cache/{toolkit}/` folder (see `notes/storage.md`). Hugging Face, torch hub, and JAX caches go there automatically. For everything else, use the shared helpers rather than hand-written download or path code: `download_weights` / `download_archive` for runtime downloads, `export_weights_dir` for libraries that read their own location variable (`CHAI_DOWNLOADS_DIR`, `FOUNDRY_CHECKPOINT_DIRS`, ...), `link_to_cache` for libraries that only look inside their installed package, and `require_weights_dir` instead of temp-dir fallbacks. If the tool reads another toolkit's weights, call that toolkit's shared `setup.sh` helper and add it to `tests/style_consistency_tests/test_shared_weights_pins.py`.

**standalone/setup.sh for tools whose assets are NOT automatically downloaded** (Subagent 1) — for assets that setup.sh cannot fetch programmatically. Two cases qualify:

  1. The asset is too large to auto-download (we won't ship multi-100GB downloads in `setup.sh`).
  2. There is no programmatic fetch path at all (license requires a manual approval flow, the only download URL is a one-time link emailed after review, etc.).

This is distinct from "gated but auto-downloadable" assets like HuggingFace gated repos: those *are* fetched by `setup.sh` once the user has a token, so use `proto_check_gated_hf_repo` (for the access check) plus `proto_resolve_weights_dir` (for the cache path). The current section is for the cases where the user has to place files on disk themselves before any setup runs.

Precheck at the top of `setup.sh`, **before** any heavy install steps:

- Resolve the asset directory with `proto_resolve_weights_dir` (so `PROTO_<TOOLKIT>_WEIGHTS_DIR` and `PROTO_MODEL_CACHE` work uniformly).
- If the user explicitly set `PROTO_<TOOLKIT>_WEIGHTS_DIR` and the asset isn't there → exit 1 (a misconfiguration; tests **fail** so the user notices).
- If nothing is configured and the default cache is empty → print `[proto-tools] ASSET_NOT_AVAILABLE: <toolkit>:<asset_kind>` to stderr, followed by provisioning steps, and exit 64. `ToolInstance` raises `MissingAssetError` and the conftest hook converts that to a pytest **skip**, so machines without the asset get clean test output instead of cascading failures.

Example: `tools/structure_prediction/x3dna/standalone/setup.sh`.

When to use which helper. The key axis is *can `setup.sh` fetch the asset programmatically* — gating is orthogonal:

| Scenario | Helper | Why |
|---|---|---|
| Setup CAN fetch the asset (public URL, or HF repo where the user has a token) | `proto_resolve_weights_dir` | Setup downloads to the resolved path — no precheck needed. |
| Setup CAN fetch but the source is gated (HF gated repo, license must be accepted) | `proto_check_gated_hf_repo` (+ `proto_resolve_weights_dir`) | Validates token + license acceptance, then proceeds with the normal download flow. |
| Setup CANNOT fetch the asset — too large to auto-download, or no programmatic fetch path (manual approval flow, one-time email link, etc.) | `proto_resolve_weights_dir` + `ASSET_NOT_AVAILABLE` sentinel, `exit 64` | Precheck at the top of `setup.sh` so unprovisioned machines skip cleanly instead of building a broken env or failing tests. |

**standalone/requirements.txt** (Subagent 1):
```
some-library>=1.0.0
numpy>=1.24.0
```

---

## AI Model Tool (GPU) — [Subagent 1: Standalone + Phase 2: Contract]

**Main tool file** (Phase 2 — Contract):
```python
from proto_tools.utils.tool_instance import ToolInstance

def run_{tool_key_snake}(inputs: {ToolName}Input, config: {ToolName}Config) -> {ToolName}Output:
    logger.debug("Using local venv for {toolkit} operation")

    result = ToolInstance.dispatch(
        "{toolkit}",
        {
            "operation": "run",
            "sequences": inputs.sequences,
            "param1": config.param1,
            "device": config.device,
            "seed": config.seed,  # Optional[int] — raw user value; None means no reproducibility requested
        },
        script_path=Path(__file__).parent / "standalone" / "inference.py",
        config=config,
    )

    return {ToolName}Output(results=result["results"])
```

**standalone/inference.py** (Subagent 1) — GPU model pattern:
```python
"""
{tool_display_name} standalone inference for ToolInstance venv execution.
"""

import json
import sys
import os
from typing import Any

from standalone_helpers import get_logger, serialize_output, set_torch_seed  # + get_random_int if a downstream sampler needs a concrete int

# REQUIRED: every .py file under standalone/ uses get_logger from standalone_helpers
# (plain logging.getLogger lands outside the worker bridge and is silently dropped).
# Use logger.update_status("...") for spinner subtitle updates.
logger = get_logger(__name__)


# Model class with lazy loading
class {ToolName}Model:
    def __init__(self):
        self._loaded = False
        self.device = None
        self.model = None

    def load(self, device: str, verbose: bool = False):
        """Load model weights to device."""
        import torch  # Heavy imports ONLY inside methods
        # For non-HF tools, resolve weight path:
        # from standalone_helpers import resolve_weights_dir
        # weights_dir = resolve_weights_dir("{toolkit}")
        # model_path = os.path.join(weights_dir, "model.pt")
        # Load model...
        self._loaded = True
        self.device = device

    def predict(self, input_data: dict) -> dict:
        """Run inference. Returns JSON-serializable dict."""
        if not self._loaded:
            self.load(input_data["device"])  # always concrete: "cpu", "cuda:0", "mps", ...
        # Run inference...
        return {"results": [...]}


_model = None

def dispatch(input_dict: dict) -> dict:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    if _model is None:
        _model = {ToolName}Model()

    # Seed handling: set_torch_seed no-ops when seed is None (no expensive
    # cuDNN determinism flags on the unseeded fast path). For downstream
    # samplers that need a concrete int, fall back via get_random_int().
    seed = input_dict.get("seed")
    set_torch_seed(seed)
    # If your model sampler needs a concrete int, add get_random_int to the
    # standalone_helpers import at the top of the file and use:
    # sampling_seed = seed if seed is not None else get_random_int()

    operation = input_dict.get("operation", "predict")
    if operation == "predict":
        return serialize_output(_model.predict(input_dict))
    else:
        raise ValueError(f"Unknown operation: {operation}")


# ---------------------------------------------------------------------------
# Device management protocol (required by DeviceManager)
# ---------------------------------------------------------------------------
def to_device(device: str) -> dict:
    """Move model to specified device (called by DeviceManager)."""
    global _model
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    else:
        return {"success": True, "device": device, "note": "model not loaded yet"}


def get_memory_stats() -> dict:
    """Report GPU memory usage (called by DeviceManager)."""
    from standalone_helpers import get_pytorch_memory_stats  # Published on PYTHONPATH by the tool runner
    global _model
    device = _model.device if _model and hasattr(_model, "device") else 0
    return get_pytorch_memory_stats(device)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("Usage: python inference.py <input.json> <output.json>")
    with open(sys.argv[1], "r") as f:
        input_data = json.load(f)
    result = dispatch(input_data)
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
```

**standalone/setup.sh for PyTorch tools** (Subagent 1):
```bash
#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

proto_install_pytorch
# If torchvision/torchaudio needed: proto_install_pytorch "" torchvision

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

# Non-HF tools that download weights:
# proto_resolve_weights_dir {toolkit}
# wget -q -O "$WEIGHTS_DIR/model.pt" "https://example.com/model.pt"

echo "{tool_display_name} setup complete!"
```

### Downloading model weights in setup.sh

When a tool needs to download model weights or archives during setup:

- Use `curl -fsSL` (not `wget` — `wget` is not available in micromamba environments)
- Use `python -c "import zipfile; ..."` (not `unzip` — `unzip` is not available in micromamba environments)
- `set -euo pipefail` at the top ensures `curl` failures are fatal — no need for explicit error checks
- For prebuilt binaries, use `proto_install_binary` from `standalone_helpers.sh` instead (see "Binary Installation" in `notes/tool-environments.md`)

```bash
# Download model weights
WEIGHTS_DIR="${VENV_PATH}/weights"
mkdir -p "$WEIGHTS_DIR"

WEIGHTS_FILE="${WEIGHTS_DIR}/model.pt"
if [ ! -f "$WEIGHTS_FILE" ]; then
    echo "Downloading model weights..."
    curl -fsSL -o "$WEIGHTS_FILE" "https://example.com/model.pt"
fi

# Download and extract a zip archive
ARCHIVE="${WEIGHTS_DIR}/data.zip"
if [ ! -f "${WEIGHTS_DIR}/data.bin" ]; then
    echo "Downloading data archive..."
    curl -fsSL -o "$ARCHIVE" "https://example.com/data.zip"
    python -c "import zipfile; zipfile.ZipFile('${ARCHIVE}').extractall('${WEIGHTS_DIR}')"
    rm -f "$ARCHIVE"
fi
```

**standalone/setup.sh for JAX tools** (Subagent 1):
```bash
#!/bin/bash
set -euo pipefail
source standalone_helpers.sh

proto_install_jax MYTOOL

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt

echo "{tool_display_name} setup complete!"
```

### Required Functions for AI Model Standalone Scripts

**All GPU tools must implement two protocol functions in their standalone scripts** (inference.py or run.py):

**IMPORTANT: Persistent vs Non-Persistent Tools**
- **Persistent tools**: Keep a global `_model` object loaded in memory between calls (e.g., ESMFold, Evo2, ESM2)
- **Non-persistent tools**: Create a new model instance on each call and unload it after (e.g., BioEmu)
- **CLI tools**: Spawn subprocesses that naturally unload after completion (e.g., Boltz2, RFDiffusion3)

#### 1. `to_device(device: str) -> dict` (PyTorch / CLI only)

Enables DeviceManager to move a model between GPUs and CPU in-process.

**Persistent PyTorch tools:**
```python
def to_device(device: str) -> dict:
    global _model
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    else:
        return {"success": True, "device": device, "note": "model not loaded yet"}
```

**CLI tools:**
```python
def to_device(device: str) -> dict:
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}
```

**JAX tools do NOT implement `to_device()`.** A JAX runtime initializes a context
on every visible GPU, so JAX tools set `pin_visible_devices=True` on the `@tool`
registration. The worker is spawned with `CUDA_VISIBLE_DEVICES` pinned to its
assigned GPU(s) (addressed as local `cuda:0..N-1`) and **respawns** on a device
change rather than moving in-process. The model is placed on its sole visible GPU
at load — there is nothing to move. See `notes/device-management.md`.

#### 2. `get_memory_stats() -> dict`

Enables DeviceManager to query GPU memory usage for monitoring.

**PyTorch tools:**
```python
def get_memory_stats() -> dict:
    from standalone_helpers import get_pytorch_memory_stats
    global _model
    device = _model.device if _model and hasattr(_model, "device") else 0
    return get_pytorch_memory_stats(device)
```

**JAX tools:**
```python
def get_memory_stats() -> dict:
    from standalone_helpers import get_jax_memory_stats
    return get_jax_memory_stats(device_index=0)
```

**Key points:**
- Both functions must be defined at module level (not inside classes)
- Import the appropriate helper from `standalone_helpers` (published on PYTHONPATH)
- `to_device()` must return a dict with `{"success": bool, "device": str}`
- `get_memory_stats()` must return a dict with `{"available": bool, "framework": str, ...}`
- The standalone helpers already include the 'framework' key in all return paths — just call them directly

---

### CLI Tools with Subprocess Calls — [Subagent 1: Standalone]

**For tools that spawn CLI subprocesses** (e.g., Boltz2, RFDiffusion3, Protenix), use `get_subprocess_device_env()` from `standalone_helpers` to ensure correct device routing when parent has `CUDA_VISIBLE_DEVICES` set.

**Why this is needed:** When DeviceManager allocates a logical device (e.g., `cuda:2`), the worker subprocess inherits the parent's `CUDA_VISIBLE_DEVICES` (e.g., `0,1,5,7`). The CLI subprocess needs the physical GPU index (e.g., `5`) mapped from the logical index (2).

**standalone/run.py** — CLI subprocess pattern:
```python
"""
{tool_display_name} standalone runner for ToolInstance venv execution.

CRITICAL: This script runs in an isolated environment and CANNOT import from proto_tools.
Only import from: stdlib, requirements.txt dependencies, and standalone_helpers (published on PYTHONPATH).
"""

import json
import subprocess
import sys

from standalone_helpers import get_logger, get_subprocess_device_env  # Published on PYTHONPATH by the tool runner

# REQUIRED: every .py file under standalone/ uses get_logger from standalone_helpers
# (plain logging.getLogger lands outside the worker bridge and is silently dropped).
logger = get_logger(__name__)


def run_operation(
    input_data: dict,
    device: str,
) -> dict:
    """Run the CLI tool with correct device environment."""
    cmd = [
        "some-cli-tool",
        "--input", input_data["input_file"],
        "--output", input_data["output_dir"],
    ]

    # Get subprocess environment with correct CUDA_VISIBLE_DEVICES
    env = get_subprocess_device_env(device)

    # Run CLI subprocess with mapped device
    subprocess.run(cmd, check=True, text=True, env=env, encoding="utf-8")

    return {"status": "success"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <input.json> <output.json>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1], "r") as f:
        input_data = json.load(f)

    device = input_data["device"]
    operation = input_data["operation"]

    if operation == "run":
        output_data = run_operation(input_data, device=device)
    else:
        raise ValueError(f"Unknown operation: {operation}")

    with open(sys.argv[2], "w") as f:
        json.dump(output_data, f)
```

**Key points:**
- Import `get_subprocess_device_env` from `standalone_helpers` (published on PYTHONPATH)
- Accept `device` parameter in operation functions
- Call `env = get_subprocess_device_env(device)` before subprocess calls
- Pass `env=env` to `subprocess.run()` or `subprocess.Popen()`
- **`cpus_per_instance` defaults to `None`** — CLI tools, even single-threaded ones, do NOT opt in to ToolPool CPU fan-out by default. The single direct call is the right answer for most CLIs because (a) tools that take `--threads` / `-num_threads` already handle their own parallelism within one subprocess, (b) cheap CLIs don't have enough per-call work to amortize spinning up N persistent workers, and (c) network-bound CLIs would multiply rate-limited requests. Leave the default unless you can answer "yes" to all of: "is per-call work heavy enough to amortize subprocess startup?", "is the tool truly single-threaded per call?", and "are items embarrassingly parallel?". PyRosetta is the only opt-in in the repo today.

---

### Batching Convention — [Subagent 1: Standalone + Phase 2: Contract]

GPU tools should include `batch_size: int = ConfigField(default=1, ...)` in their config.

**Rules:**
- Default is always `1` — safe by default, prevents OOM errors
- The standalone `inference.py` implements the batching loop (chunking inputs, iterating)
- Generators and constraints pass `batch_size` through to tool configs — they never batch themselves
- Higher `batch_size` = more GPU memory, higher throughput

**ToolPool CPU fan-out interaction:**
- The default `cpus_per_instance = None` means CPU tools run as a single direct call regardless of `pool.cpus`. This is the right answer for tools that batch internally — one subprocess processes all items, the standalone's batching loop runs efficiently in-process, no per-item IPC overhead.
- Opt in to fan-out (override `cpus_per_instance` to a positive int) only when per-call work is heavy enough to amortize N worker subprocesses spinning up. The repo's only opt-in is PyRosetta (heavy `init`, multi-second per pose, independent poses).
- GPU tools are unaffected — `cpus_per_instance` is ignored when `gpus_per_instance > 0`.

---

## Compile-from-Source Tool — [Subagent 1: Standalone]

For tools distributed as C/C++ source (no prebuilt binaries or pip packages), compile during setup. No `binary_config.py` or `requirements.txt` needed.

**standalone/setup.sh** (Subagent 1):
```bash
#!/bin/bash
set -euo pipefail

echo "Setting up {tool_display_name}..."

# Check for compiler
if ! command -v g++ &>/dev/null; then
    echo "ERROR: g++ not found. Install a C++ compiler (e.g., apt install g++)." >&2
    exit 1
fi

# Compile from source
BUILD_DIR=$(mktemp -d)
git clone --depth 1 https://github.com/{org}/{repo}.git "$BUILD_DIR/src"

BIN_DIR="$(dirname "$(which python)")"
g++ -O3 -ffast-math -lm -o "$BIN_DIR/{ToolBinary}" "$BUILD_DIR/src/{source}.cpp"

rm -rf "$BUILD_DIR"
echo "{tool_display_name} setup complete!"
```

**Key differences from CPU/GPU patterns:**
- Check for `g++`/`gcc`/`cmake` before compiling
- Use `BUILD_DIR` (not `TMPDIR`) to avoid shadowing the environment variable
- No `requirements.txt` or `binary_config.py`
- Binary is compiled directly into the venv's `bin/` directory

**Canonical examples:** TMalign (`tools/structure_alignment/tmalign/`) and USalign (`tools/structure_alignment/usalign/`)

---

## Iterable cardinality (1:1) — [Phase 2: Contract]

When `@tool()` declares `iterable_input_fields` and `iterable_output_field`, `len(output.{iterable_output_field})` must equal the length of the (primary) input list and correspond by position. Per-item cache stitching, duplicate dedup, and the diversification test all assume this.

If the tool produces N samples per input (`num_sequences_per_structure`, `num_designs`, `n_batches * diffusion_batch_size`, etc.), **bundle the N samples inside a per-input wrapper** — don't flatten. The wrapper is the iterable element.

**`iterable_input_fields` is always a list** (primary first). Use a single element for an ordinary iterable (`iterable_input_fields=["sequences"]`). When the input carries index-parallel sibling lists that must stay aligned (e.g. structure-prediction `complexes` + `msas`, one `ComplexMSAs` per complex), list them together: `iterable_input_fields=["complexes", "msas"]`. The framework slices, dedups, and cache-keys the whole group as one — siblings stay aligned and a `None` field is skipped.

| Tool | N comes from | Wrapper |
|---|---|---|
| `proteinmpnn-sample` | `num_sequences_per_structure` | `ProteinMPNNSequences` (parallel `list[str]` / `list[float]`) |
| `ligandmpnn-sample` | `num_sequences_per_structure` | `LigandMPNNSequences` (extends `DesignedSequences`) |
| `rfdiffusion3-design` | `n_batches * diffusion_batch_size` | `RFdiffusion3Designs` (`spec_key` + `list[RFdiffusion3Structure]`) |

Point `iterable_output_field` at the wrapper list, not the flattened inner samples. Drop fields from the inner item that are constant within a bundle (they live on the wrapper).

---

## Input = per-item, Config = shared (the I/O invariant) — [Phase 2: Contract]

Model every field by asking: **is there conceptually one of these per item, or one for the whole batch?**

1. **Shared whole-batch parameter or collection → Config.** Applies wholesale to every item (e.g. a search database every query is compared against). Putting it in Config also keeps the per-item cache key correct *by construction* — the key is `item + config`, so anything shared is always keyed.
2. **Per-item value, usually uniform → Input, broadcastable parallel field.** Conceptually one-per-item but frequently the same. Supply **one → broadcast to all items**; supply **N → strict 1:1**.
3. **Per-item value, strict 1:1 → Input parallel field, must equal N.** One distinct value per item; broadcasting would be wrong.

Categories 2 and 3 are members of `iterable_input_fields`. A per-item value is most often modeled by bundling it *inside* the iterable element (e.g. `inputs: list[ScoringStructureInput]`, each carrying its own `chains_to_score`); a top-level parallel sibling list (category 2/3) is the alternative when the value can't live on the element.

**Broadcastable fields (category 2).** Mark with `InputField(..., broadcastable=True)` and add the field to `iterable_input_fields`. The field must be `list[...] | None`. `BaseToolInput.broadcast_parallel_fields(primary_field)`, called from a `model_validator(mode="after")`, normalizes a length-1 value to the primary's length N at construction — so by the time dedup/cache/partition runs it is an ordinary aligned sibling (folded into the per-item key, sliced with the primary). Length must be 1 or N, else it raises.

```python
class Boltz2AffinityInput(StructurePredictionInput):  # primary = "complexes"
    binder_chain: list[SingleChainSelection | None] | None = InputField(
        default=None, broadcastable=True, title="Binder Chain",
        description="Ligand chain to score per complex; one value broadcasts to all, None auto-detects.",
    )
# @tool(..., iterable_input_fields=["complexes", "msas", "binder_chain"])
# StructurePredictionInput's after-validator calls self.broadcast_parallel_fields("complexes").
```

**There are cases where broadcasting is not the correct option.** It fits `binder_chain` (the same chain label is meaningful across complexes). It is **wrong for `msas`**: broadcasting one MSA across *different* complexes silently mis-pairs alignments, so `msas` stays a strict 1:1 sibling (not broadcastable). Only mark a field broadcastable when a single value applied to every item is genuinely correct.

---

## Caching Patterns — [Phase 2: Contract]

Add `cacheable=True` to the `@tool()` decorator. The wrapper auto-selects strategy:
- **Iterable tools** (have `iterable_input_fields`) → per-item cache (strip/stitch). Requires the 1:1 cardinality contract above.
- **Non-iterable tools** → whole-output cache

```python
# Per-item caching (tools processing lists/batches):
@tool(key="{tool_key}", ..., iterable_input_fields=["sequences"], iterable_output_field="results", cacheable=True)
def run_{tool_key_snake}(inputs, config) -> Output:

# Whole-output caching (tools with single output):
@tool(key="{tool_key}", ..., cacheable=True)
def run_{tool_key_snake}(inputs, config) -> Output:
```

No separate imports needed — caching is built into the `@tool()` decorator.
Set `stochastic=True` when outputs depend on `config.seed`. For cacheable tools, unseeded calls skip cache and iterable dispatches skip dedup so duplicate items diverge via per-item RNG. The framework does **not** unroll multi-item dispatches — the tool advances its own RNG per item internally (e.g. `torch.manual_seed(seed + i)` inside the per-prompt loop). For non-cacheable tools, it's metadata only.

---

## Export Chain (`__init__.py` at all 4 levels) — [Subagent 5: Export Chain]

**You MUST update ALL 4 levels.** Missing any level breaks imports.

### Level 1: Tool `__init__.py`
`tools/{category}/{toolkit}/__init__.py`:
```python
from .{tool_key_snake} import (
    {ToolName}Config,
    {ToolName}Input,
    {ToolName}Output,
    run_{tool_key_snake},
)

__all__ = [
    "{ToolName}Config",
    "{ToolName}Input",
    "{ToolName}Output",
    "run_{tool_key_snake}",
]
```

**Note:** Sort `__all__` alphabetically.

### Level 2: Category `__init__.py`
`tools/{category}/__init__.py` — add imports:
```python
# {ToolName}
from .{toolkit} import (
    {ToolName}Config,
    {ToolName}Input,
    {ToolName}Output,
    run_{tool_key_snake},
)

# ... existing imports ...

__all__ = [
    # ... existing exports ...
    # {ToolName}
    "{ToolName}Config",
    "{ToolName}Input",
    "{ToolName}Output",
    "run_{tool_key_snake}",
]
```

### Level 3: Master `tools/__init__.py`
`tools/__init__.py` — add import block and __all__ entries:
```python
# {Category} - {ToolName}
from .{category} import (
    {ToolName}Config,
    {ToolName}Input,
    {ToolName}Output,
    run_{tool_key_snake},
)

# In __all__:
__all__ = [
    # ... existing ...
    # {ToolName}
    "{ToolName}Config",
    "{ToolName}Input",
    "{ToolName}Output",
    "run_{tool_key_snake}",
]
```

### Level 4: Package `__init__.py`
`proto_tools/__init__.py` — this file uses `from proto_tools.tools import *` so no changes needed IF the tool is properly added to `tools/__init__.py`'s `__all__`.
