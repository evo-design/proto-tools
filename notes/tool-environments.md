# Tool Environments Reference

This note covers standalone tool environment setup, compute dependency management, and environment isolation. For model weight storage and `PROTO_HOME` configuration, see [storage.md](storage.md).

<img src="../guides/assets/tool-environments/architecture.svg" alt="Your script calls into proto-tools, which dispatches each tool into its own isolated environment." width="560">

<img src="../guides/assets/tool-environments/lifecycle.svg" alt="The first call detects hardware, installs the environment, and downloads weights before running the tool, while a cached call runs it immediately." width="560">

## Compute Dependency Management

Tools with PyTorch/JAX dependencies use **centralized hardware detection** (`utils/compute_deps.py`) to automatically select compatible package versions based on the host's NVIDIA driver and CUDA versions.

**How it works**

1. `persistent_worker.py` calls `detect_compute_environment()` when building the subprocess environment
2. Detection inspects `nvidia-smi` output to extract driver and CUDA versions
3. Compatibility matrices map driver major versions to package version constraints
4. Environment variables are injected into the subprocess before `setup.sh` runs
5. Tool setup scripts consume these variables to install the right package versions

**Environment variables passed to the subprocess**

| Variable | Example Value | Description |
|---|---|---|
| `DETECTED_COMPUTE_PLATFORM` | `"cuda"` or `"cpu"` | Hardware platform detected |
| `DETECTED_DRIVER_VERSION` | `"570"` | NVIDIA driver major version |
| `DETECTED_CUDA_VERSION` | `"12"` | CUDA toolkit major version |
| `RECOMMENDED_TORCH_SPEC` | `"torch>=2.8,<3"` | PyTorch version constraint for detected driver |
| `RECOMMENDED_TORCH_INDEX` | `"https://download.pytorch.org/whl/cu128"` | PyTorch wheel index for detected driver and CPU architecture |
| `RECOMMENDED_JAX_SPEC` | `"jax[cuda12]>=0.4.20,<1"` | JAX version constraint with CUDA plugin |
| `RECOMMENDED_JAX_VARIANT` | `"cuda12"` | JAX CUDA variant (cuda12, cuda13) |
| `RECOMMENDED_TORCH_FLOOR` | `"2.9.1"` | Minimum torch version available on an index that omits older releases (currently cu130) |
| `FLASH_ATTN_CUDA_ARCHS` | `"120"` | `linux-aarch64` only: restricts `flash-attn` source builds to the detected GPU architecture |

Because `flash-attn` does not publish prebuilt wheels on platforms like `linux-aarch64`, setup builds it from source there. By default its build ignores `TORCH_CUDA_ARCH_LIST` and compiles kernels for four architectures; setting `FLASH_ATTN_CUDA_ARCHS` to the detected GPU family avoids the extra compile time. Listing `FLASH_ATTN_CUDA_ARCHS` under `[passthrough]` in `env_vars.txt` lets a caller override the detected value.

Every tool env is created with `pip` and `uv` (pinned by `UV_VERSION` in `proto_tools/utils/tool_instance.py`, or by the tool's optional `uv_version.txt`, as described in [uv Version Override](#uv-version-override)), so `setup.sh` calls `uv pip install` directly and never installs uv itself.

The PyTorch wheel index depends on both CPU architecture and driver version. On `linux-aarch64`, for example, `cu128`/`cu129` wheels cannot JIT-compile kernels for newer GPU architectures, so `compute_deps.py` consults a per-architecture table first and selects `cu130` (PyTorch 2.9+) on `linux-aarch64` with driver 580+. `proto_install_cuda_toolkit` matches the CUDA toolkit major version to the selected torch build so CUDA extensions compile with a matching `nvcc`.

Triton compiles kernels with the `ptxas` bundled in its wheel, which rejects newer GPU architectures if it lags behind the toolkit. `proto_use_cuda_env_ptxas` points Triton at the env's own `ptxas` via `TRITON_PTXAS_PATH` (respecting any caller-set value), and `proto_install_cuda_toolkit` calls it automatically for CUDA 13 + `cu130` builds. Envs that install their own CUDA toolkit can call it directly.

### Standard PyTorch Setup Pattern

See `esm2`, `esmfold`, `boltz2` for reference implementations:

```bash
#!/bin/bash
set -euo pipefail

# Install hardware-aware PyTorch version (from centralized detection)
echo "Installing PyTorch: ${RECOMMENDED_TORCH_SPEC:-torch} (platform: ${DETECTED_COMPUTE_PLATFORM:-unknown})"
uv pip install "${RECOMMENDED_TORCH_SPEC:-torch}" --extra-index-url "${RECOMMENDED_TORCH_INDEX}"

echo "Installing remaining dependencies..."
uv pip install -r requirements.txt
```

### Standard JAX Setup Pattern

See `alphagenome` for reference:

```bash
JAX_VARIANT="${TOOL_JAX_VARIANT:-${RECOMMENDED_JAX_VARIANT:-cuda12}}"
JAX_SPEC="${TOOL_JAX_SPEC:-${RECOMMENDED_JAX_SPEC:-jax[cuda12]>=0.5,<1}}"

echo "Detected platform: ${DETECTED_COMPUTE_PLATFORM:-unknown}"
echo "Installing JAX: ${JAX_SPEC}"
uv pip install "${JAX_SPEC}"
```

### TensorFlow Setup Pattern

Because there is no centralized TensorFlow recommendation (only PyTorch and JAX), TF tools install it directly in setup.sh, branching on `DETECTED_COMPUTE_PLATFORM`. See `spliceai` for reference:

```bash
if [ "${DETECTED_COMPUTE_PLATFORM:-cpu}" = "cuda" ]; then
    uv pip install "tensorflow[and-cuda]~=2.15.0"
else
    uv pip install "tensorflow~=2.15.0"
fi
```

Pin `tensorflow~=2.15.0` to keep Keras 2, because Keras 3 in TF &ge;2.16 cannot load older `.h5` models. This forces `python_version.txt` to `3.11`, since TF 2.15 has no py3.12 wheels.

### Tool-Specific Overrides

Tools can override centralized recommendations via env_vars.txt or tool-specific environment variables (e.g., `SPLICE_TRANSFORMER_TORCH_SPEC`, `ALPHAGENOME_JAX_SPEC`, `SPLICEAI_TF_SPEC`).

### Patching Installed Packages

uv hardlinks each installed file from its cache into every env that installs the same package, so envs on the same torch build share one copy of it. A `setup.sh` that patches an installed file must therefore write a new file and swap it in, never rewrite it in place. An in-place write (Python's `open(path, "w")` or `Path.write_text`) edits the shared copy, and the patch appears in every other env holding that file. `sed -i` and `os.replace` both give the env a separate copy:

```python
with open(path + ".proto-patch", "w") as f:
    f.write(content)
os.replace(path + ".proto-patch", path)
```

`tests/style_consistency_tests/test_setup_patches_replace_files.py` enforces this for every `setup.sh` that touches site-packages.

### Pinned-Version Tools

Some tools have hard version pins for ABI compatibility with pre-built wheels (flash-attn, transformer-engine). These tools explicitly pin torch versions in their setup.sh and should NOT be migrated to use dynamic version selection:
- `evo1`: `torch==2.7.1` (flash-attn ABI compatibility)
- `evo2`: `torch==2.11.0+cu129` (vLLM 0.26.0 CUDA 12.9 wheel compatibility)
- `borzoi`: `torch==2.7.1` (flash-attn wheel compatibility)

Wrap hard pins in `$(proto_torch_spec "torch==2.7.1")`. It leaves the pin unchanged unless
`RECOMMENDED_TORCH_FLOOR` is set and newer than the pin (in which case it bumps to `torch==<floor>`).
Only exact `==X.Y.Z` and `==X.Y.*` pins are adjusted; ranges pass through unchanged.

PyTorch prunes old wheels from `download.pytorch.org/whl/<variant>`, so a pinned torch can stop
resolving even when this repository has not changed. uv's default `first-index` strategy will not fall back to PyPI.
Affected pins pass `--index-strategy unsafe-best-match` on the install line.
`tests/tool_infra_tests/test_torch_index_pruning.py` dry-runs every pin against each variant when run with
`--with-network`, which the Integration Tests workflow does.

### Dependency Caps

`proto_tools/utils/dependency_caps.txt` sets upper version limits for releases
that cause known failures. Each limit applies only to the affected machines.
Each line gives the cap, the affected machines (`all`, or `driver<N` for
NVIDIA drivers below `N`), and a link describing the failure.

```
triton<3.9    # driver<580: 3.9 builds sm_90+ kernels that CUDA 12 drivers reject (https://...)
```

Each environment build writes the applicable caps to `<env>/dependency_caps.txt`.
It uses `UV_CONSTRAINT` and `PIP_CONSTRAINT` to apply them during installation,
including to indirect dependencies. If no cap applies to a machine, the newest
release is installed. Caps are read when an environment is built. Changing them
or using the environment on another machine does not rebuild it.
`$MAMBA_BIN install` lines are not constrained.

A break in a single tool is capped in that tool's `setup.sh` instead, as Mol-1 does with `triton<3.9`. Add such constraints to `UV_CONSTRAINT`: a `--constraint` flag replaces it, which drops the caps.

### Overriding a Package's Own Pins

Because `uv` strictly enforces package metadata, an overly tight upper bound on `torch` or a
platform-missing transitive dependency can block installation. Use `proto_uv_override_file` to
override package constraints (or drop a dependency with a never-matching marker):

```bash
uv pip install -r requirements.txt --override "$(proto_uv_override_file torch 'tensorflow-cpu; sys_platform == "never"')"
```

It writes one requirement per argument into the env and prints the file path. `--override` composes
with `UV_CONSTRAINT` (so global caps still apply and conflicting overrides fail), and ejected
setups (`PROTO_<TOOLKIT>_STANDALONE_DIR`) source the same helper.

### Compatibility Matrices

Based on official sources (PyTorch RELEASE.md, JAX docs, NVIDIA CUDA compatibility):

**PyTorch** (driver → torch version):
- Driver 570+: torch 2.8+ (CUDA 12.8 native support)
- Driver 550-569: torch 2.5+ (CUDA 12.4 native support)
- Driver 535-549: torch 2.4+ (CUDA 12.2, cu126 via forward compat)
- Driver 525-534: torch 2.4+ (CUDA 12.0-12.1, cu126 via forward compat)
- Driver &lt;525: torch 2.1-2.3 (CUDA 11.x era)

**JAX** (driver + CUDA → jax version + variant):
- Driver 525+: jax[cuda12] 0.4.20+ (all CUDA 12.x)
- Driver 580+: jax[cuda13] 0.4.20+ (CUDA 13.x)
- CUDA &lt;12: jax[cuda11] 0.4.20+ (CUDA 11.x)

See `tests/tool_infra_tests/test_compute_deps.py` for comprehensive test coverage.

## Tools that run in the main process

A toolkit's `standalone/` directory gives its tools an isolated environment, and each call
dispatches into a worker subprocess inside it. A tool whose toolkit has no `standalone/`
directory and which uses no GPU is `in_process`: its computation happens in the main process,
with no dispatch into a tool environment. `ToolSpec.in_process` derives this.

Tools in one toolkit can differ. `blast-search` is a client for NCBI's BLAST web service and
never touches the BLAST+ environment that `local-blast-search` and `blast-create-db` run in.
Register such a tool with `in_process=True`:

```python
@tool(key="blast-search", in_process=True, local_only="...", ...)
```

The declaration is rejected where it changes nothing (a toolkit without `standalone/` is already
derived as in process) and on a GPU tool. GPU placement is enforced at the boundary where a call
is dispatched to a worker: `ToolInstance.dispatch` takes a `DeviceManager` allocation or lease for
the GPU, then starts the worker subprocess with `CUDA_VISIBLE_DEVICES` pinned to it. A tool running
in the main process never crosses that boundary, so nothing would allocate, pin, or evict its GPU.

Whether an in-process tool is deployed is a separate decision:

- A tool whose work is a call to someone else's API (the `database_retrieval` fetchers,
  `blast-search`), or too cheap to be worth a container (`random-protein-sample`), declares
  `local_only` and is never deployed. A call naming a remote device runs in the main process.
- A tool that does local computation (`structure-metrics`, `pdockq2`, `crispr-guides-enumerate`)
  is deployed, so a remote device takes the work off the caller's machine. These tools need only
  proto-tools, so they share one app, `proto-tools-in-process`: add a method to
  `InProcessService` rather than a new service. `tests/modal_tests/test_local_only_not_deployed.py`
  enforces both halves.

## Hosted execution

`PROTO_IS_HOSTED_ENV=1` marks a process that runs tools on behalf of another
user, such as a proto-modal container. This variable is set by the hosted
environment, and proto-tools reads it to determine whether the call needs
configuration adjustments for hosted execution.

Hosted environments cannot provision large datasets on demand, so proto-modal
excludes tools that require them. `run_preprocess` adjusts a config for these
restrictions before freezing it. Any config with an `msa_search_config` field
gets `search_mode="remote"`, because the local `uniref30-2302` database is
hundreds of gigabytes. Tool configs do not override anything for this; the rule
is kept in one place.

This adjustment applies only when `preprocess` runs in the hosted process,
including the MCP path. Python API callers prepare work on their local machine
and are unaffected.

A remote search uses a different database, so a hosted prediction will not match a local one. That
is logged, but the log does not reach the output's `warnings` because `preprocess` runs before
the wrapper starts capturing them.

## Debugging Env Setup (`PROTO_ENV_VERBOSE`, `PROTO_ENV_LOG_DIR`)

When `ToolInstance._create_env()` runs `standalone/setup.sh` to build a tool's venv, the subprocess output is normally captured quietly and only surfaced on failure (via `STATUS.txt` and the raised `RuntimeError`). Two environment variables let you see more detail.

- `PROTO_ENV_VERBOSE=1` streams each line of `setup.sh`'s output live to the caller's stderr as the subprocess runs. Useful for watching long installs (PyTorch, flash-attn, transformer-engine, etc.) in real time and for diagnosing hangs.
- `PROTO_ENV_LOG_DIR=<path>` copies the complete log to `<PROTO_ENV_LOG_DIR>/<toolkit>_setup.log` after `setup.sh` exits (success or failure). Useful when the env directory itself is ephemeral and you want the log to survive a rollback.

Regardless of either flag, the combined output is always written to `<env_path>/setup.log` during setup, so you can inspect it after the fact from any env that still has its files on disk.

Setup records the build driver and installed PyTorch/JAX CUDA builds in `STATUS.txt` (`Driver: 580`, `Torch CUDA build: cu130`, `JAX CUDA build: cuda13`). If an env on shared storage is later opened on a host whose driver is too old for the installed CUDA build, proto-tools warns and rebuilds it (skipping the check when no GPU is present, the driver is unreadable, or the record predates this format), producing an env that works on both the older and newer nodes.

The setup hash covers every file next to `setup.sh` (by name and content), excluding Python sources, `platforms.yaml`, dotfiles, and subdirectories, so auxiliary files read by `setup.sh` (pinned releases, constraints) must live beside it. When setup files change—or the env was built without a GPU / for a newer driver—the existing env is moved to `<env_path>.previous` during rebuild. If the rebuild fails, the working env is restored, the failed log is saved to `<env_path>/failed_setup.log`, and `STATUS.txt` records `Last failed rebuild`, `Last failed setup hash`, `Last failed error`, and `Last failed log` so subsequent attempts warn. A successful rebuild starts clean and clears those records.

Both variables default to off, so setup output stays quiet unless a caller opts in. See `tests/tool_infra_tests/test_tool_instance.py::test_run_setup_script_*` for the behavior contract.

## Overriding a tool's standalone env (`PROTO_<TOOLKIT>_STANDALONE_DIR`)

When a tool's packaged `standalone/` setup does not work on your machine (a cluster needs a different CUDA wheel, a pinned version has to change, an install step needs patching) you can override the whole env definition without editing the installed package. This works identically whether proto-tools was installed editable (`pip install -e`) or as a regular wheel, since the override points at a directory you control rather than at the package. Use the following command and environment variable together.

- `proto-tools eject-standalone <toolkit> [--dir DIR] [--backend BACKEND]` copies the tool's packaged env-def directory (resolving shared envs) into `DIR/<toolkit>/` (default `./proto_standalone/<toolkit>/`), or a backend folder's into `DIR/<toolkit>__<backend>/`, giving you an editable copy of every file the env is built from (`setup.sh`, `python_version.txt`, `requirements.txt`, `env_vars.txt`, `binary_config.py`, ...). It always copies the packaged baseline, ignoring any active override.
- `PROTO_<TOOLKIT>_STANDALONE_DIR=<path>` makes `ToolInstance._resolve_env_def` use `<path>` as the env-def dir instead of the packaged one. `<TOOLKIT>` is the toolkit's **folder name** uppercased (e.g. `esm2` → `PROTO_ESM2_STANDALONE_DIR`), not a tool registration key like `esm2-embed`. `eject-standalone` accepts either form and prints the exact variable to export. The override builds under an isolated env name (`<toolkit>__override_<hash>_env`), so it never overwrites the packaged environment and two projects pointing at different override dirs get separate envs on disk. Editing the override's files triggers the usual setup-hash rebuild. A backend folder `standalone_<backend>/` takes `PROTO_<TOOLKIT>__<BACKEND>_STANDALONE_DIR` and builds as `<toolkit>__<backend>__override_<hash>_env`. An out-of-tree toolkit's env is likewise namespaced, as `<toolkit>__ext_<hash>_env` (see `external-toolkits.md`).

**What the override changes.** The override changes *how the environment is built* (which wheels, which CUDA build, which install steps), never what the tool computes. `run.py`, `inference.py`, and the modules they import are not ejected and are always loaded from the installed package, so a tool's results stay attributable to the version of proto-tools that produced them. `binary_config.py` is the one Python file that is ejected, because it configures the binary install rather than the computation. If an override directory left over from an older release still contains `run.py` or `inference.py`, proto-tools logs a warning that the file is ignored.

Typical flow:

```bash
proto-tools eject-standalone esm2                   # -> ./proto_standalone/esm2/
# edit ./proto_standalone/esm2/setup.sh
export PROTO_ESM2_STANDALONE_DIR=$PWD/proto_standalone/esm2
# the next call to an esm2 tool builds from your version of the standalone folder that lives at the location you specified above
```

proto-tools reads the variable from the process environment (`os.environ`). It does not parse `.env` or `.envrc` files itself. To scope the override to one project instead of setting it globally in `.bashrc`, export it in that project's shell, or use `direnv` (its `.envrc` is loaded into your shell on `cd`, so the variable reaches proto-tools through the environment). A bare `.env` file only takes effect if you load it yourself (`direnv`'s `dotenv` directive, `python-dotenv`, `export $(...)`, etc.). If `PROTO_<TOOLKIT>_STANDALONE_DIR` is set but the path is not a directory or is missing `setup.sh`/`python_version.txt`, env resolution fails immediately with a message that names the variable, the path, and how to produce a valid directory.

This works whether proto-tools is run from a clone or pip-installed, editable or non-editable.

## Conda Environment Registration

micromamba records every environment it creates in `~/.conda/environments.txt`, and offers no way to opt out: `register_envs` is a conda setting micromamba does not implement, and there is no flag or variable for it. So proto-tools removes each environment it creates from that registry immediately afterwards, and removes anything nested inside it once `setup.sh` has run, since a `setup.sh` that builds environments of its own with `MAMBA_BIN` registers those too.

Only the environment a build just created is removed. Registrations proto-tools did not write in that build are left alone, its own from earlier builds included, so an entry that is already in the file stays there. The registry is a convenience listing, and an environment missing from it still works, so nothing is gained by reaching further.

An environment a `setup.sh` builds outside the environment it is setting up, such as one in a scratch directory it makes itself, is not removed, so build nested environments under `VENV_PATH`. A nested environment also stays registered for as long as `setup.sh` runs, since the removal happens when it finishes; a build killed partway leaves that entry behind. The removal rewrites the file whole, so an entry another program appends between the read and the rewrite is lost, which can drop an environment registered at that moment from `conda env list`. The environment itself is unaffected, and conda and micromamba take no lock on this file either.

On macOS the same `condarc` also sets `always_copy: true` so micromamba copies rather than hardlinks packages into each env. Without this, the macOS dynamic loader can resolve a hardlinked binary back to the package cache where `@loader_path` libraries don't exist, causing intermittent `Library not loaded` crashes.

`setup.sh` gets `MAMBA_ROOT_PREFIX=PROTO_HOME/.micromamba` beside `MAMBA_BIN`, so its own `$MAMBA_BIN create` calls (a CUDA toolkit, a `--platform` prefix) use the same root as the env itself. Their packages come from the one package cache beside the envs, hardlinked rather than copied (except on macOS), and the archive cleanup after a build covers them. Without it they fall back to the user's default micromamba root, which may sit on another filesystem. Do not set `MAMBA_ROOT_PREFIX` in `setup.sh`.

## Architecture and `--platform` Forcing

A conda prefix holds packages from exactly one subdir. `ToolInstance._create_env` creates the tool env natively (`micromamba create -p $VENV_PATH python=...` on the host's subdir), so **`setup.sh` must never pass `--platform` to a `micromamba install -p "$VENV_PATH"`**. Doing so mixes subdirs inside one prefix. The build can succeed, but the tool then fails at first invocation with dyld's `incompatible architecture` (foreign-arch executables resolving `@rpath` against the prefix's native libraries).

When a package genuinely has no build for the host arch, give it a separate internally consistent prefix instead. `gene_annotation/crispr_tracr_rna` is the reference: its x86_64-only bioconda dependencies (`vmatch`, `scikit-learn=0.22.1`) go into `$VENV_PATH/conda_deps` via `micromamba create --platform osx-64`, leaving the tool env native. Before reaching for either, check whether conda-forge already ships the package for the host subdir. bioconda's coverage of `osx-arm64` is thin, and channel order (`-c conda-forge` first) is often the whole fix.

`tests/style_consistency_tests/test_conda_platform_forcing.py` enforces the `install` half of this rule across every `setup.sh`.

## env_vars.txt

Each tool's `standalone/env_vars.txt` supports three sections:
- `[passthrough]`: Variable names copied from the parent environment (e.g., `HF_TOKEN`)
- `[set]`: Literal `KEY=VALUE` assignments, with `${VENV_PATH}` interpolation
- `[no_passthrough]`: Variable names whose parent value is **blocked** from leaking into the subprocess. For `LD_LIBRARY_PATH` this also skips the `$CONDA_PREFIX/lib` append, though the host directory containing `libcuda.so.1` is still added so GPU init works, and `[set]` entries still apply. Use this for tools whose pip-bundled libs (e.g. JAX's RPATH'd CUDA wheels) get ABI-shadowed by the parent's libs. It applies to the worker only. `setup.sh` runs with the same environment a toolkit that lists nothing here already gets, parent `LD_LIBRARY_PATH` and `$CONDA_PREFIX/lib` included, since host tools such as a cluster's module-loaded `git` may need them to build.

**Always passed through** (`_BASE_PASSTHROUGH` in `persistent_worker.py`): identity, locale, temp dirs, Hugging Face and proto paths, `PROTO_HIDDEN_ACCELERATORS`, the PyTorch MPS settings (`PYTORCH_ENABLE_MPS_FALLBACK`, `PYTORCH_MPS_HIGH_WATERMARK_RATIO`), package caches, network proxies, and TLS trust (`SSL_CERT_FILE`, `SSL_CERT_DIR`, `REQUESTS_CA_BUNDLE`, `CURL_CA_BUNDLE`, `GIT_SSL_CAINFO`, `GIT_SSL_CAPATH`, `PIP_CERT`). Everything else is blocked unless a tool lists it under `[passthrough]`. If HTTPS fetches in `setup.sh` fail certificate verification, for example `git` reporting `error setting certificate file: /etc/pki/tls/certs/ca-bundle.crt` inside a container whose CA bundle lives elsewhere than where the host's `git` was built to look, export the matching variable before running, e.g. `GIT_SSL_CAINFO=/etc/ssl/certs/ca-certificates.crt`.

**Auto-set environment variables** (always injected by `_build_subprocess_env()`):
- `CONDA_PREFIX`: set to the **tool env path** (not the parent conda env) so uv/pip install into the correct environment
- `VIRTUAL_ENV`: set to the **tool env path** for uv >=0.10 compatibility
- `PATH`: `tool_env/bin` > `cuda/bin` (cuda workers) > parent PATH entries > system dirs > `foundation_env/bin` (when the foundation env is in use)
- `JAX_COMPILATION_CACHE_DIR`: a per-toolkit directory beside the model weights, so JAX tools reuse compiled programs across processes (see [storage.md](storage.md#jax-compilation-cache)). A tool opts out with an empty `JAX_COMPILATION_CACHE_DIR=` under `[set]`
- `LD_LIBRARY_PATH`: tool-specific `[set]` paths > parent `LD_LIBRARY_PATH` entries > `$CONDA_PREFIX/lib` (the latter two are skipped when `LD_LIBRARY_PATH` is in `[no_passthrough]`, in which case just the host's `libcuda.so.1` dir is appended)

## Foundation Environment (git, curl, make, cmake, pkg-config, ar, gcc, g++)

`setup.sh` scripts assume `git`, `curl`, `make`, `cmake`, `pkg-config`, `ar`, `gcc`, and `g++` are on `PATH` (tools like `bindcraft`/`pyrosetta` compile DAlphaBall via `make`, and AlphaFold3 builds a C++ extension whose CMake build needs `ar` for static libraries). The list lives in `foundation_env.FOUNDATION_TOOLS`. When the host already provides every one of them with `gcc`/`g++` major version `>= MIN_FOUNDATION_GCC`, `ToolInstance._ensure_foundation_env` is a no-op. Otherwise it provisions a shared micromamba env at `PROTO_HOME/.foundation_env/` (`git curl make cmake pkg-config binutils`, pinning `gcc>=MIN_FOUNDATION_GCC` / `gxx>=MIN_FOUNDATION_GCC`) and prepends its `bin/` to the setup script's `PATH`. Tool subprocesses (persistent workers, one-shot runs, `run_in_env`) get it too, but **last** on `PATH`, so it only fills gaps: Triton compiles a C launcher with `gcc` when it initializes and `torch.compile` JIT-compiles C++, so a host with no compiler needs it at run time, while a host that provides `gcc`/`curl`/binutils keeps using them. Ahead of the host, its conda-forge builds would change run-time behavior: they target a glibc 2.34 sysroot (libraries they build fail to load on older glibc), current gcc is newer than `nvcc` accepts, and its `curl` trusts only conda's CA bundle. If an existing foundation environment is missing any of these tools,
`ToolInstance` installs only the missing packages. Set `PROTO_USE_FOUNDATION_ENV=1` to force-install or `=0` to force-skip the probe.

## GCC/nvcc Compatibility for CUDA JIT Tools

Tools that JIT-compile CUDA C++ extensions install a compatible GCC from conda-forge. The GCC version is chosen per-tool based on the CUDA toolkit version.

**CUDA → max GCC mapping:**
- CUDA 12.1: GCC ≤12
- CUDA 12.4: GCC ≤13.2
- CUDA 12.6: GCC ≤14
- CUDA 12.8: GCC ≤14

**Per-tool versions:**
- **evo1** (CUDA 12.1): `"gcc=12.*" "gxx=12.*" "sysroot_linux-64=2.17"`
- **protenix** (CUDA 12.1): `"gcc=12.*" "gxx=12.*" "sysroot_linux-64=2.17"`
- **evo2** (CUDA 12.9): `"gcc=14.*" "gxx=14.*"` via `proto_install_cuda_toolkit`, with `CC`/`CXX`/`CUDA_HOME` set in `env_vars.txt`. vLLM ships prebuilt wheels, but Triton (Evo 2 Flash kernels) and FlashInfer (vLLM sampler) JIT-compile at runtime

**Why sysroot 2.17 for GCC 12 tools:** conda-forge GCC packages pull in the latest sysroot by default, but sysroot 2.34+ adds `_Float32`/`_Float16` typedefs in `<stdlib.h>` that nvcc 12.1's EDG parser rejects, so pinning to glibc 2.17 avoids this.

**Pattern:**
1. Pass `cuda-nvcc` (pinned to the toolkit version: `cuda-version` alone does not hold it) and `gcc`/`gxx` (+ `sysroot_linux-64` if needed) as extra packages to `proto_install_cuda_toolkit`, with the toolkit version pinned
2. Call `proto_cuda_build_env`. It exports `CUDA_HOME` and `CUDA_TARGETS_INCLUDE`, links the `targets/<arch>/include` headers into `$CUDA_HOME/include` (the only place torch's `cpp_extension` looks), repairs a dangling `libcudart.so`, and puts the env's `nvcc`, headers and libraries on the build paths
3. If the tool also compiles CUDA code at runtime, set `CC`/`CXX` to the env's compilers in `sitecustomize.py`. Otherwise the runtime build uses the system gcc, which nvcc may reject

## Cache Management for ABI-Sensitive Packages

Tools that install C++ extensions with ABI dependencies (torch, flash-attn, transformer-engine) must clear package manager caches to prevent compatibility issues. Cached wheels may be built against different PyTorch/CUDA/compiler versions, causing runtime failures with symbols like `undefined symbol: _ZN3c105ErrorC2ENS_14SourceLocationESs`.

**Standard pattern for ABI-sensitive tools** (evo1, evo2, borzoi):

```bash

# Clear caches BEFORE installing any ABI-sensitive packages
echo "Clearing package caches for ABI-sensitive dependencies..."
uv cache clean torch 2>/dev/null || true
uv cache clean flash-attn 2>/dev/null || true
uv cache clean transformer-engine 2>/dev/null || true  # if used

# Install with --refresh flag as defense-in-depth
echo "Installing torch..."
uv pip install torch==X.Y.Z --extra-index-url "${RECOMMENDED_TORCH_INDEX}" --refresh

echo "Installing flash-attn..."
uv pip install --no-build-isolation flash-attn==A.B.C --refresh

# Validate the deepest import used by runtime code
if ! python -c "import flash_attn_2_cuda" 2>/dev/null; then
    echo "flash-attn wheel has ABI mismatch, rebuilding from source..."
    uv pip install --no-build-isolation --no-binary flash-attn --reinstall-package flash-attn flash-attn==A.B.C
fi
```

**Key requirements:**
1. Clear caches early (`uv cache clean <package>`)
2. Use `--refresh` on all ABI-sensitive installs
3. Validate deep imports (e.g., `flash_attn_2_cuda`), not just Python wrappers
4. Use `2>/dev/null || true` for graceful failure

**For direct URL installs** (e.g., GitHub release wheels), use pip's `--force-reinstall`.

**Reference implementations:**
- `proto_tools/tools/causal_models/evo1/standalone/setup.sh`
- `proto_tools/tools/causal_models/evo2/standalone/setup.sh`
- `proto_tools/tools/sequence_scoring/borzoi/standalone/setup.sh`

## Python Version Specification

Every tool with a `standalone/` directory must ship a `standalone/python_version.txt` that pins its Python version. The consistency tests fail if any tool is missing the file, and `ToolInstance._get_python_version` raises `FileNotFoundError` on setup for a tool whose file is missing.

**Format:** keyed lines, with a required `default` and optional per-platform overrides. Comments (`#` to end of line) and blank lines are ignored. Whitespace around `:` is stripped, and keys are lowercased.

```text
# Comments and blank lines are allowed.
default: 3.11
linux: 3.10            # OS-only fallback (any Linux)
linux-aarch64: 3.10    # specific arch override (most specific)
darwin-arm64: 3.10
```

**Lookup (most specific wins):**

1. Exact `{system}-{machine}` key, e.g. `linux-aarch64`
2. OS-only `{system}` key, e.g. `linux`
3. `default` (required catch-all)

The lookup key is built as `f"{platform.system().lower()}-{platform.machine()}"`:

| Platform | Specific key | OS key |
|---|---|---|
| Linux x86_64 | `linux-x86_64` | `linux` |
| Linux ARM | `linux-aarch64` | `linux` |
| macOS Intel | `darwin-x86_64` | `darwin` |
| macOS Apple Silicon | `darwin-arm64` | `darwin` |

**Validation:** every value must be `major.minor[.patch]` with `major == 3` and `minor >= 8`. All values are validated up front, so a typo in any override fails on any developer's machine, not just the affected platform.

**When to use overrides:** declare a per-platform override only when a tool's upstream dependency is unavailable for the default Python on that platform (e.g., PyRosetta on `linux-aarch64` only ships py39/py310 builds, so it pins `linux-aarch64: 3.10`). Use the OS-only tier when an entire OS family needs a different version. The reference example is `proto_tools/tools/structure_scoring/pyrosetta/standalone/python_version.txt`.

**Rebuilds:** the file content **and the resolved version** are both included in the environment setup hash, so any edit triggers a rebuild and two platforms with different resolved versions get distinct hashes (matters when `PROTO_HOME` is on shared storage).

**Consistency tests:** every shipped `python_version.txt` is validated by `tests/style_consistency_tests/test_python_version_consistency.py` (one parametrized result per tool). Parser unit tests live in `tests/tool_infra_tests/test_python_version_files.py`.

## uv Version Override

Every tool env is created with `uv` pinned to `UV_VERSION` in `proto_tools/utils/tool_instance.py`. A tool whose build breaks on that release can ship an optional `standalone/uv_version.txt` to pin a different one:

```text
default: 0.11.33
```

It uses the same keyed format and platform lookup as `python_version.txt`; values must be `major.minor.patch`. The file's content and resolved version are part of the setup hash, so adding or editing it rebuilds that tool's env. Bumping `UV_VERSION` itself rebuilds nothing: uv runs only while an env is built, so a finished env does not depend on it. Parser unit tests live in `tests/tool_infra_tests/test_uv_version_files.py`.

## Verified platforms

Each backend folder (`standalone/` for `reference`, or `standalone_<backend>/`) can include an optional `platforms.yaml` listing the platforms (`linux-x86_64`, `linux-aarch64`, `darwin-arm64`) where that toolkit and backend are verified. An omitted file defaults to `linux-x86_64` only. Toolkits using a shared env keep their own `platforms.yaml` next to `shared_env.txt` (shared env directories never contain one), because two models sharing an env may not support the same platforms. Ejected override directories supersede the packaged file. Mock toolkits under `tools/testing/` list all three platforms.

```yaml
linux-x86_64:
linux-aarch64:
  build_note: Compiles flash-attn from source. Creating the environment may take longer on this platform.
darwin-arm64:
  incompatible: Needs vmatch, which is closed source and only distributed for Linux x86_64.
```

- **Verified:** maps to empty, or to a `build_note` logged as a warning whenever the env starts building on that platform. Keep build notes user-facing and general—name what is compiled, end with `Creating the environment may take longer on this platform.`, and omit timings or host names.
- **Incompatible:** maps to an `incompatible` reason for genuine platform limitations that cannot be fixed in setup (fix build bugs instead of marking them incompatible). Incompatible platforms count as unverified.

On an incompatible platform, `ToolInstance` emits `UnverifiedPlatformWarning` once per `(toolkit, backend folder)` per process before building or launching (captured in logs and `output.warnings`); on other unverified platforms it logs the same message at `INFO` and still proceeds. Setting `PROTO_STRICT_PLATFORMS=1` raises `UnverifiedPlatformWarning` before building regardless of `PROTO_CAPTURE_ERRORS` (checked only by `ToolInstance`, never inside workers).

During automatic backend resolution, verified backends are tried ahead of unverified ones (`toolkit_platforms_dir` in `proto_tools/utils/platforms.py`); tools without standalone envs are verified everywhere. To verify a new platform, run tests with `--try-unverified-platforms` (see `notes/testing.md`), update `platforms.yaml`, and regenerate toolkit READMEs with `scripts/generate_hardware_tables.py` (enforced by `test_platforms_files.py` and `test_hardware_tables.py`).

## Backend Folders

Backends run from `standalone/` (`reference`) or `standalone_<backend>/` (when a backend needs its own worker or env; otherwise it shares `standalone/`). Every backend folder follows the same layout:

- A worker script (`inference.py` or `run.py`).
- An optional `platforms.yaml`.
- Either standalone env files (`setup.sh`, `python_version.txt`, and optional `requirements.txt`, `uv_version.txt`, `env_vars.txt`, `binary_config.py`) or a `shared_env.txt` naming a [shared env](#shared-environments)—never both.

```
mock_mps_tool/
├── standalone/                 # reference: torch env, mock_mps_tool_env
│   ├── inference.py
│   ├── setup.sh
│   ├── python_version.txt
│   └── platforms.yaml
└── standalone_mock_metal/      # mock_metal: its own small env, mock_mps_tool__mock_metal_env
    ├── inference.py
    ├── setup.sh
    ├── python_version.txt
    └── platforms.yaml
```

Envs are named `<toolkit>_env` (`standalone/`) or `<toolkit>__<backend>_env` (`standalone_<backend>/`); shared envs keep their shared name. Override a backend folder with `PROTO_<TOOLKIT>__<BACKEND>_STANDALONE_DIR` (producing `<toolkit>__<backend>__override_<hash>_env`). `test_backend_folders.py` rejects `standalone_<name>/` folders that don't match a registered backend, and toolkit source hashes cover all backend folders (see `notes/versioning.md`).

## Shared Environments

Multiple tools may rely on the same dependencies. For example, ESM3 and ESM C, which both come from `Biohub/esm`, can share a single micromamba environment on disk, which avoids duplicating environments when adding a sibling model.

**Layout:**

```
proto_tools/
├── shared_envs/
│   └── biohub_esm/                 # one env definition
│       ├── setup.sh
│       ├── requirements.txt
│       └── python_version.txt
└── tools/
    └── masked_models/
        ├── esm3/
        │   └── standalone/
        │       ├── shared_env.txt   # contents: "biohub_esm"
        │       └── inference.py     # ESM3-specific dispatch
        └── esmc/
            └── standalone/
                ├── shared_env.txt   # contents: "biohub_esm"
                └── inference.py     # ESM C-specific dispatch
```

**How it resolves:** When a backend folder (`standalone/` or `standalone_<backend>/`) contains a `shared_env.txt` marker, `ToolInstance._resolve_env_def()` reads the marker, looks up `proto_tools/shared_envs/<name>/`, and uses that directory's `setup.sh` / `requirements.txt` / `python_version.txt` / `env_vars.txt` for env construction. The on-disk env path becomes `<tool envs root>/<name>_env/` so all tools opting into the same shared env collide on the same physical directory and skip redundant setup.

**`inference.py` always lives per-tool.** Only env-construction inputs are shared, and each tool ships its own dispatch logic.

**Validation:**

- A tool with both `shared_env.txt` and `setup.sh` raises (ambiguous).
- A `shared_env.txt` pointing to a non-existent shared env raises with a clear error at dispatch time.
- An empty `shared_env.txt` raises.

**Concurrency:** Before checking or rebuilding an environment, `ToolInstance`
takes a lock file beside it (`.<env dir name>.build.lock`), shared by every tool
that uses the environment and every process resolving the same tool envs root
(`PROTO_HOME/proto_tool_envs/`, or `PROTO_TOOL_ENVS` where set). Processes with
different envs roots share no environments and so take different locks.
If another process holds the lock, the waiting process logs a message. After
acquiring the lock, it checks the environment again and reuses the finished build.

**When to use a shared env:**

- Two or more tools install the same heavy Python package and the same Python version.
- A new tool ships in an upstream package that already has a wrapper using the shared-env pattern.

**When NOT to use:** Tools with conflicting Python versions, conflicting framework version pins, or genuinely independent dependency sets.

**Out-of-tree toolkits:** a toolkit defined by a downstream package can also name a shared env in its package's `shared_envs/` directory (next to its `tools/`), built as `<name>__ext_<hash>_env`, or borrow a packaged toolkit's env with `toolkit:<name>` in `shared_env.txt`. Packaged toolkits share only through `shared_envs/`. See `external-toolkits.md`.

**Migration note:** When a tool adopts a shared env (e.g. `esm3` migrated to `biohub_esm`), its on-disk env directory changes from `<toolkit>_env/` to `<shared_name>_env/`. The old directory is orphaned but harmless, and users can manually delete `<tool envs root>/<old_name>_env/` to reclaim disk.

## Binary Installation

Tools needing external binaries must install them with `proto_install_binary` (which runs `utils/install_binary.py`). Never use raw `curl`/`wget` in `setup.sh`.

1. Create `standalone/binary_config.py` with:
   - `URLS`: dict mapping `(system, machine)` tuples to download URLs (use `"arm64"` not `"aarch64"`)
   - `extract(archive_path: Path, bin_dir: Path)`: extracts/copies binaries into bin/
2. In `setup.sh`, `source standalone_helpers.sh` and call `proto_install_binary <toolkit>`.

`proto_install_binary` loads `binary_config.py` from the directory `setup.sh` runs in, so the config travels with the env definition: a shared env keeps it in `shared_envs/<name>/`, and a `PROTO_<TOOLKIT>_STANDALONE_DIR` override uses the copy `eject-standalone` made, edits included. The same call works from an out-of-tree toolkit (see `external-toolkits.md`).

See blast or mmseqs for the standard pattern, and for platform-independent tools (e.g., Java JARs), use the same URL for all platform keys.

The downloader streams chunks with a per-read socket timeout, validates the final size against `Content-Length` so silent truncation surfaces as a retryable error, and retries with exponential backoff (see `_MAX_DOWNLOAD_RETRIES`, `_INITIAL_RETRY_DELAY_SECONDS`, `_BACKOFF_MULTIPLIER`, `_MAX_RETRY_DELAY_SECONDS`, `_SOCKET_TIMEOUT_SECONDS` in `install_binary.py`).

## Compile-from-Source Tools

Tools distributed as C/C++ source compile during `setup.sh`, so no `binary_config.py` or `requirements.txt` is needed. The script just checks for the compiler (`g++`), clones the source, compiles into the venv's `bin/`, and cleans up. Use `BUILD_DIR` (not `TMPDIR`) for the temporary clone directory. See TMalign/USalign (`tools/structure_alignment/`) as canonical examples.

Some upstream repos ship prebuilt `x86_64`-only helper binaries. Two setup helpers replace the common
ones on other architectures using isolated prefixes (leaving the env's main solve and PyRosetta's
`zlib 1.2.13` pin intact): `proto_install_mkdssp <link>` symlinks conda-forge's DSSP 4.6.0 `mkdssp`,
and `proto_build_dalphaball <dest>` compiles DAlphaBall (Rosetta's BUNS SASA helper) with a
`DT_RPATH` pointing at its `gfortran`/`gmp` prefix. Binder-design toolkits (`bindcraft`, `germinal`,
`freebindcraft`) call them on `linux-aarch64` so setup fails cleanly instead of shipping an unusable
`x86_64` binary.

## Standalone Helpers for CLI Subprocess Device Routing

For tools that spawn CLI subprocesses (Boltz2, RFDiffusion3, Protenix, AlphaFold3), `get_subprocess_device_env()` ensures correct device routing when the parent process has `CUDA_VISIBLE_DEVICES` set.

**The problem:** When DeviceManager allocates a logical device (e.g., `cuda:2`), CLI subprocesses need the physical GPU index mapped from the logical index.

**The solution:** the `standalone_helpers/` package (`utils/standalone_helpers_source/standalone_helpers/device.py`) provides `get_subprocess_device_env(device: str) -> dict[str, str]`:

```python
from standalone_helpers import get_subprocess_device_env

env = get_subprocess_device_env("cuda:2")  # Maps to physical GPU; "mps" returns the env unchanged
subprocess.run(cmd, env=env)
```

**Delivery mechanism:** helpers are never copied. `_build_subprocess_env()` publishes
`proto_tools/utils/standalone_helpers_source/` to every tool subprocess:

- on `PYTHONPATH`, so standalone scripts resolve `import standalone_helpers`
- on `PATH`, so `setup.sh` resolves `source standalone_helpers.sh` (bash searches `PATH` for a
  sourced name containing no slash)
- as `PROTO_STANDALONE_HELPERS_DIR`, for the worker bootstrap's `sys.path` ordering and as an
  escape hatch when running a tool env's interpreter by hand

Tool envs contain the tool's dependencies but not `proto_tools`, which is why the helpers have
to be published rather than imported normally. Because nothing is written, proto-tools never
needs its own install directory to be writable at runtime.

**Consistency enforcement:** The parametrized test `tests/tool_infra_tests/test_device_manager/test_tool_device_consistency.py::test_standalone_protocol_compliance` verifies that any tool making subprocess calls imports `get_subprocess_device_env()` and passes its result as `env=`.

## Device movement: `to_device()` (routed tools) vs. `pin_visible_devices` (pinned tools)

Evo 2 Flash uses a GPU-bound vLLM engine: `gpu_only=True` and `pin_visible_devices=True` make DeviceManager restart its worker on eviction or a GPU change. It deliberately omits the `to_device()` hook.

**Movable PyTorch tools** (ESMFold, ESM2, etc.) implement a `to_device(device: str) -> dict` function in their standalone script. DeviceManager calls it via the worker bootstrap when `ToolInstance.to(device)` is invoked, moving the loaded model between devices **in-process** (CPU offload, GPU↔GPU):
```python
def to_device(device: str) -> dict:
    global _model
    if _model is not None and _model._loaded:
        _model.to_device(device)
        return {"success": True, "device": device}
    return {"success": True, "device": device, "note": "model not loaded yet"}
```
The wrapper's `.to_device()` uses `move_model_to_device()` from `standalone_helpers`. It calls `model.to()`, frees the old GPU's cache (`empty_cache`, for cuda or mps) when moving off it, and makes the new GPU current (`set_current_cuda_device`), so later `.cuda()` calls and Triton kernels follow the model. A movable tool's worker sees every GPU, so it must also *load* on the leased device: see the routing rules in `notes/device-management.md`. On an Exclusive_Process host these tools are pinned too, and respawn instead of moving.

**JAX tools** (AlphaFold2, ProteinMPNN, AlphaGenome, …) do **not** implement `to_device()`. A JAX runtime initializes a context on *every* visible GPU, so these tools set `pin_visible_devices=True` on the `@tool` registration. The worker is then spawned with `CUDA_VISIBLE_DEVICES` restricted to its assigned physical GPU(s), which it addresses as local `cuda:0..N-1`, and the model is placed on its sole visible GPU at load — there is nothing to move. Because `CUDA_VISIBLE_DEVICES` is fixed for a process, a JAX worker cannot reach another GPU in-process, so DeviceManager **respawns** it on a device change (and kills it on eviction). The user-facing `device=` selection is unchanged; the logical→physical mapping is internal. See `notes/device-management.md`.

Pinning is not JAX-specific — it is the pattern for any runtime that picks its own device and cannot be routed (SpliceAI's TensorFlow, BioEmu's in-process JAX ColabFold). `rfd4-design` and `rfd4-inverse-folding` hold a PyTorch model in memory but still pin, because upstream builds its Lightning trainer with `devices=N` and claims local `cuda:0..N-1`; a logical index cannot be imposed on it from inside the process. Their `to_device()` is therefore a documented no-op. The trade is deliberate: pinning costs CPU offload (eviction kills the worker) but is what makes `device="cuda:1"` land on the right GPU instead of silently running on `cuda:0`.

`AlphaGenome` additionally sets `gpu_only=True`: its black-box model cannot be CPU-offloaded usefully (CPU compilation takes 10+ minutes), so eviction kills the worker and the next dispatch reloads on GPU.

**Neither pattern works, use `gpu_only=True`**

Some tools can't even do the reload-based pattern safely. The first run works, but the second run crashes the worker, either in the same process or in a fresh subprocess, usually because of an upstream bug in how the library tracks CUDA or XLA state across runs. Mark these with `gpu_only=True` in the `@tool()` decorator:

```python
@tool(
    key="alphagenome-predict-variants",
    ...
    uses_gpu=True,
    gpu_only=True,
    ...
)
```

The framework then changes two things for this tool:

1. **It refuses CPU dispatch up front.** Calling the tool with `config.device="cpu"` raises `ValueError` immediately, so misconfigurations fail clearly instead of crashing deep inside the worker.
2. **On LRU eviction, it kills the worker outright.** Instead of sending `to_device("cpu")` (which would hit the broken reload path), the framework calls `worker.stop()`, logs a warning, and drops the reference. The next time this tool is dispatched, a brand-new subprocess is spawned on GPU from scratch, with fresh imports, fresh model load, and fresh compile. It's slow but always correct.

`gpu_only=True` implies `uses_gpu=True`, which the framework checks at registration. `alphagenome-predict-variants` opts in because the other alphagenome variants don't exhibit the consecutive-dispatch crash and so use plain reload-based.

**CLI tools** (Boltz2, RFDiffusion3, BLAST, etc.):
```python
def to_device(device: str) -> dict:
    return {"success": True, "device": device, "note": "CLI tool, auto-unloads"}
```

When implementing new movable tools, add `to_device()` to `standalone/inference.py` or `standalone/run.py` following the pattern above. The model wrapper class should have a `to_device(device: str)` method for actual device moves.
