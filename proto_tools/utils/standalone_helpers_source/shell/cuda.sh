# shellcheck shell=bash
# Sourced by standalone_helpers.sh. The micromamba CUDA toolkit and building against it.


# ---------------------------------------------------------------------------
# proto_install_cuda_toolkit [constraint] [--no-cudnn] [extra_packages...]
#
# Install CUDA toolkit locally via micromamba. Installs cuda-toolkit,
# cuda-cudart-dev, and cudnn by default. Accepts optional constraint
# override and extra packages. --no-cudnn skips cudnn, for toolkits whose
# torch wheels bring their own. The first argument is always the constraint;
# pass "" to auto-detect it before any other argument.
#
# Example:
#   proto_install_cuda_toolkit                         # auto-detect version
#   proto_install_cuda_toolkit "12.4.*"                # pin CUDA version
#   proto_install_cuda_toolkit "" cuda-nvcc "gcc=12.*" # add extra packages
#   proto_install_cuda_toolkit "" --no-cudnn           # auto-detect, skip cudnn
#
# Follow it with proto_cuda_build_env when setup compiles CUDA extensions.
#
# Reference: tools/inverse_folding/fampnn/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_install_cuda_toolkit() {
    local cuda_constraint="${1:-}"
    shift 2>/dev/null || true
    local cudnn="cudnn" arg
    local extra_packages=()
    for arg in "$@"; do
        if [ "$arg" = "--no-cudnn" ]; then
            cudnn=""
        else
            extra_packages+=("$arg")
        fi
    done

    if [ -z "$cuda_constraint" ]; then
        local cuda_major="${DETECTED_CUDA_VERSION:-12}"
        # Match the toolkit to the torch build: torch's extension builder rejects an nvcc of
        # another CUDA major. cu130 torch (linux-aarch64, driver 580+) gets CUDA 13.0; elsewhere
        # a CUDA 13 driver still runs cu128 torch, so it gets 12.8.
        if [[ "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
            cuda_constraint="13.0"
        elif [ "$cuda_major" -ge 13 ] 2>/dev/null; then
            echo "proto_install_cuda_toolkit: detected CUDA ${cuda_major}; capping to 12.8 to match cu128 torch"
            cuda_constraint="12.8"
        else
            cuda_constraint="${cuda_major}.*"
        fi
    fi

    echo "Installing CUDA toolkit ${cuda_constraint} locally via micromamba..."

    # Pin cuda-version to force all sub-packages to the same CUDA generation.
    # cuda-version is available on conda-forge for versions the nvidia channel lacks.
    local packages=(
        "cuda-version=${cuda_constraint}"
        "cuda-toolkit=${cuda_constraint}"
        "cuda-cudart-dev=${cuda_constraint}"
    )
    if [ -n "$cudnn" ]; then
        packages+=("$cudnn")
    fi
    if [ ${#extra_packages[@]} -gt 0 ]; then
        packages+=("${extra_packages[@]}")
    fi

    local cuda_log="/tmp/cuda_install.$$.log"
    if ! "$MAMBA_BIN" create -y -p "$VENV_PATH/cuda_env" -c nvidia -c conda-forge \
        "${packages[@]}" 2>&1 | tee "$cuda_log"; then
        echo "ERROR: proto_install_cuda_toolkit (constraint=${cuda_constraint}) failed at $VENV_PATH/cuda_env via $MAMBA_BIN; tail of log ($cuda_log):" >&2
        tail -5 "$cuda_log" >&2
        exit 1
    fi
    # Triton's bundled ptxas can predate CUDA 13 GPUs and reject their architecture, so cu130 envs use this one.
    if [[ "$cuda_constraint" == 13* && "${RECOMMENDED_TORCH_INDEX:-}" == */cu130 ]]; then
        proto_use_cuda_env_ptxas
    fi
}


# ---------------------------------------------------------------------------
# proto_cuda_build_env
#
# Make the cuda_env from proto_install_cuda_toolkit usable for compiling CUDA
# extensions (flash-attn, torch cpp_extension). Exports CUDA_HOME and
# CUDA_TARGETS_INCLUDE, links the target headers into $CUDA_HOME/include (the
# only place torch's cpp_extension looks), repairs a dangling libcudart.so, and
# puts the env's nvcc, headers and libraries first on the build paths. Install
# cuda-nvcc and a gcc/gxx that nvcc accepts as extra packages first.
#
# Example:
#   proto_install_cuda_toolkit "12.1" "cuda-nvcc=12.1" "gcc=12.*" "gxx=12.*"
#   proto_cuda_build_env
#
# Reference: tools/causal_models/evo1/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_cuda_build_env() {
    export CUDA_HOME="$VENV_PATH/cuda_env"
    local target item cudart
    target=$(ls "$CUDA_HOME/targets/" 2>/dev/null | head -1 || true)
    if [ -z "$target" ]; then
        echo "ERROR: proto_cuda_build_env: no CUDA target directory under $CUDA_HOME/targets/" >&2
        exit 1
    fi
    export CUDA_TARGETS_INCLUDE="$CUDA_HOME/targets/$target/include"

    mkdir -p "$CUDA_HOME/include"
    for item in "$CUDA_TARGETS_INCLUDE"/*; do
        [ -e "$item" ] || continue
        [ -e "$CUDA_HOME/include/$(basename "$item")" ] || ln -s "$item" "$CUDA_HOME/include/"
    done

    # micromamba can leave libcudart.so pointing at a version it did not install
    if [ -L "$CUDA_HOME/lib/libcudart.so" ] && [ ! -e "$CUDA_HOME/lib/libcudart.so" ]; then
        cudart=$(ls "$CUDA_HOME/lib"/libcudart.so.[0-9]* 2>/dev/null | head -1 || true)
        [ -z "$cudart" ] || ln -sf "$(basename "$cudart")" "$CUDA_HOME/lib/libcudart.so"
    fi

    export PATH="$VENV_PATH/bin:$CUDA_HOME/bin:$PATH"
    export CPATH="${CPATH:+$CPATH:}$CUDA_HOME/include:$CUDA_TARGETS_INCLUDE"
    export CXXFLAGS="${CXXFLAGS:-} -I$CUDA_HOME/include -I$CUDA_TARGETS_INCLUDE"
    export LDFLAGS="${LDFLAGS:-} -L$CUDA_HOME/lib"
    export LIBRARY_PATH="${LIBRARY_PATH:+$LIBRARY_PATH:}$CUDA_HOME/lib"
    export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    echo "CUDA_HOME=$CUDA_HOME (target $target); nvcc: $(command -v nvcc || echo missing); gcc: $(command -v gcc || echo missing)"
}


# ---------------------------------------------------------------------------
# proto_use_cuda_env_ptxas
#
# Point Triton at the env's cuda_env ptxas (from proto_install_cuda_toolkit)
# instead of the one it bundles, which can predate the GPU, reject its
# architecture and fail every Triton kernel. A .pth line sets
# TRITON_PTXAS_PATH at interpreter start-up with setdefault, so a caller's
# own setting still wins.
#
# Reference: tools/causal_models/evo1/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_use_cuda_env_ptxas() {
    local ptxas="$VENV_PATH/cuda_env/bin/ptxas" site
    "$ptxas" --version >/dev/null
    site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
    echo "import os; os.environ.setdefault('TRITON_PTXAS_PATH', '$ptxas')" > "$site/proto_triton_ptxas.pth"
}
