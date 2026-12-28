# Standalone Helpers

**This directory is made available to every tool subprocess without copying it.**

Tool environments contain the tool's dependencies but not `proto_tools`, so
`_build_subprocess_env()` puts this directory on the subprocess's `PYTHONPATH`
(for `inference.py` / `run.py`) and on its `PATH` (so `setup.sh` can
`source standalone_helpers.sh`), and exports it as
`PROTO_STANDALONE_HELPERS_DIR`. Nothing is written into the installed package,
so proto-tools works from a read-only install.

In tool code, import from the published name, `from standalone_helpers import ...`.
Do not use the full dotted path to this directory.

## Layout

- **`standalone_helpers/`** — Python package of helpers, split by concern:
  - `device.py` — subprocess device env, JAX device resolution, model/params device movement
  - `memory.py` — `get_pytorch_memory_stats`, `get_jax_memory_stats`
  - `msa_usage.py` — `count_a3m_rows`, `report_msa_rows_loaded` (log MSA rows a backend loaded; warn when supplied rows never reach it)
  - `seeding.py` — `get_random_int`, `set_torch_seed`, `set_jax_seed`
  - `weights.py` — `resolve_weights_dir`
  - `compression.py` — `compress_array`, `is_compressed_array` (large-array IPC wire format)
  - `page_cache.py` — `warm_weights` (pre-read a checkpoint before it is memory-mapped, only where page faults are slow and it is not cached yet; the host's env warm-up uses the same measurements)
  - `recovery.py` — `is_checkpoint_corruption_error`, `retry_on_checkpoint_corruption` (re-download truncated checkpoints)
  - `__init__.py` — re-exports every public name for backward compat

Imported by standalone scripts via `from standalone_helpers import ...` (package entry point) or
`from standalone_helpers.seeding import ...` (specific submodule).

Standalone worker environments import this package off `PYTHONPATH` and may not
have the full `proto_tools` package importable.

- **`standalone_helpers.sh`** — Bash helper functions for `setup.sh` scripts.
  Sourced via `source standalone_helpers.sh`, which sources one file per topic from `shell/`
  and lists every function:
  - `compute.sh` — PyTorch and JAX installs, torch pins and overrides
  - `cuda.sh` — the micromamba CUDA toolkit and building against it
  - `builds.sh` — source builds, git checkouts and prebuilt binaries
  - `weights.sh` — weights directories, shared weights and gated HuggingFace access
  - `downloads.sh` — downloads, checksums and cross-process locks

## Editing

Edit the source files in this directory. Changes take effect on the next tool invocation with
no environment rebuild. When adding a new helper, add it to the appropriate
submodule and re-export it from `standalone_helpers/__init__.py`.

Keep only published helpers in this directory. It is added to both `PATH` and
`PYTHONPATH` inside every tool environment, so any script or module placed here
becomes available to all tools.
