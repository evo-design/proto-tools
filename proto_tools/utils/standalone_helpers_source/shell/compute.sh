# shellcheck shell=bash
# Sourced by standalone_helpers.sh. PyTorch and JAX installs, and torch pins and overrides.


# ---------------------------------------------------------------------------
# proto_install_pytorch [torch_spec] [extra_packages...]
#
# Install PyTorch using the centralized RECOMMENDED_TORCH_SPEC from
# compute_deps.py. Accepts an optional override for tools that pin versions.
# Additional packages (e.g., torchvision, torchaudio) are installed from the
# same index to ensure version compatibility.
#
# Example:
#   proto_install_pytorch                          # use recommended spec
#   proto_install_pytorch "torch==2.6.0"           # pin specific version
#   proto_install_pytorch "" torchvision            # recommended torch + torchvision
#
# Reference: tools/masked_models/esm2/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_install_pytorch() {
    local torch_spec="${1:-${RECOMMENDED_TORCH_SPEC:-torch}}"
    shift 2>/dev/null || true
    echo "Installing PyTorch: ${torch_spec} (platform: ${DETECTED_COMPUTE_PLATFORM:-unknown})"
    uv pip install "${torch_spec}" "$@" --extra-index-url "${RECOMMENDED_TORCH_INDEX}" --refresh
}


# ---------------------------------------------------------------------------
# proto_torch_spec <torch_spec>
#
# Print the torch spec to install for a toolkit that pins torch. An index that
# serves no torch as old as an exact pin (cu130 starts at 2.9) exports
# RECOMMENDED_TORCH_FLOOR from compute_deps.py; a "pkg==X" or "pkg==X.*" pin
# older than that floor's major.minor becomes "pkg==<floor>". Every other spec,
# and every spec on an index without a floor, prints unchanged.
#
# Example:
#   BORZOI_TORCH_SPEC=$(proto_torch_spec "torch==2.7.1")  # torch==2.9.1 on cu130
#
# Reference: tools/sequence_scoring/borzoi/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_torch_spec() {
    python - "$1" "${RECOMMENDED_TORCH_FLOOR:-}" <<'PY'
import re
import sys

spec, floor = sys.argv[1], sys.argv[2]
pin = re.fullmatch(r"([A-Za-z0-9_.-]+)==(\d+(?:\.\d+)*)(\.\*)?", spec)
older = pin and floor and tuple(map(int, pin[2].split(".")))[:2] < tuple(map(int, floor.split(".")))[:2]
print(f"{pin[1]}=={floor}" if older else spec)
PY
}


# ---------------------------------------------------------------------------
# proto_uv_override_file <requirement>...
#
# Write the requirements, one per line, to a file inside the env and print its
# path, for `uv pip install --override`. An override replaces what any package
# declares for that dependency (e.g. a torch cap that has no wheel here); a
# 'name; sys_platform == "never"' line drops the dependency. Overrides leave
# UV_CONSTRAINT alone, so the dependency caps still apply.
#
# Example:
#   uv pip install -r requirements.txt --override "$(proto_uv_override_file torch)"
#
# Reference: tools/structure_prediction/chai1/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_uv_override_file() {
    local file
    file=$(mktemp "$VENV_PATH/uv_override.XXXXXX")
    printf '%s\n' "$@" > "$file"
    echo "$file"
}


# ---------------------------------------------------------------------------
# proto_install_jax [TOOL_PREFIX]
#
# Install JAX with the centralized recommendation. Accepts an optional tool
# prefix for per-tool override env vars (e.g., ALPHAFOLD2_JAX_SPEC).
#
# Example:
#   proto_install_jax                    # use recommended spec
#   proto_install_jax ALPHAFOLD2         # check ALPHAFOLD2_JAX_SPEC first
#
# Reference: tools/structure_prediction/alphafold2/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_install_jax() {
    local tool_prefix="${1:-}"
    local jax_variant jax_spec

    if [ -n "$tool_prefix" ]; then
        local variant_var="${tool_prefix}_JAX_VARIANT"
        local spec_var="${tool_prefix}_JAX_SPEC"
        jax_variant="${!variant_var:-${RECOMMENDED_JAX_VARIANT:-cuda12}}"
        jax_spec="${!spec_var:-${RECOMMENDED_JAX_SPEC:-jax[cuda12]>=0.5,<1}}"
    else
        jax_variant="${RECOMMENDED_JAX_VARIANT:-cuda12}"
        jax_spec="${RECOMMENDED_JAX_SPEC:-jax[cuda12]>=0.5,<1}"
    fi

    echo "Detected platform: ${DETECTED_COMPUTE_PLATFORM:-unknown}"
    echo "Installing JAX: ${jax_spec} (variant: ${jax_variant})"
    uv pip install "${jax_spec}"
}
