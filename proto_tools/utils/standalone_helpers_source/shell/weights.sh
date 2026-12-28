# shellcheck shell=bash
# Sourced by standalone_helpers.sh. Weights directories, shared weights and gated HuggingFace access.


# ---------------------------------------------------------------------------
# proto_resolve_weights_dir <toolkit>
#
# Set the shell variable WEIGHTS_DIR based on PROTO_MODEL_CACHE.
# Mirrors the Python resolve_weights_dir() logic in standalone_helpers/weights.py.
#
# Priority:
#   1. PROTO_{TOOL_NAME}_WEIGHTS_DIR (per-tool override)
#   2. PROTO_MODEL_CACHE:
#      - (default/unset): {PROTO_HOME}/proto_model_cache/{toolkit}/weights
#      - /absolute/path:  /absolute/path/{toolkit}/weights (shared directory)
#      - IN_ENV:          {VENV_PATH}/model_weight_cache (legacy, per-venv)
#      - NONE:            {VENV_PATH}/weights (fallback)
#
# When PROTO_WEIGHTS_RECORD is set (proto-tools sets it while running setup.sh),
# the toolkit and folder are appended to that file, so proto-tools can check the
# folder's files on later runs and set the environment up again if they go missing.
#
# Example:
#   proto_resolve_weights_dir fampnn
#   echo "Weights at: $WEIGHTS_DIR"
#
# Reference: tools/inverse_folding/fampnn/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_resolve_weights_dir() {
    local toolkit="$1"
    local tool_upper
    tool_upper=$(echo "$toolkit" | tr '[:lower:]' '[:upper:]')
    local override_var="PROTO_${tool_upper}_WEIGHTS_DIR"
    local override="${!override_var:-}"

    if [ -n "$override" ]; then
        WEIGHTS_DIR="$override"
    elif [ "${PROTO_MODEL_CACHE:-}" = "IN_ENV" ]; then
        WEIGHTS_DIR="${VENV_PATH}/model_weight_cache"
    elif [ "${PROTO_MODEL_CACHE:-}" = "NONE" ]; then
        WEIGHTS_DIR="${VENV_PATH}/weights"
    elif [ -n "${PROTO_MODEL_CACHE:-}" ]; then
        WEIGHTS_DIR="${PROTO_MODEL_CACHE}/${toolkit}/weights"
    else
        # Default: PROTO_HOME/proto_model_cache/ directory
        local _proto_home="${PROTO_HOME:-$HOME/.proto}"
        WEIGHTS_DIR="${_proto_home}/proto_model_cache/${toolkit}/weights"
    fi
    mkdir -p "$WEIGHTS_DIR"
    if [ -n "${PROTO_WEIGHTS_RECORD:-}" ]; then
        printf '%s\t%s\n' "$toolkit" "$WEIGHTS_DIR" >> "$PROTO_WEIGHTS_RECORD"
    fi
}


# ---------------------------------------------------------------------------
# proto_ensure_af2_params
#
# Make sure the AlphaFold2 parameters are in alphafold2's weights directory and
# set AF2_PARAMS_DIR to that params/ folder. alphafold2, bindcraft, freebindcraft,
# germinal, and bioemu all read this one copy (~5.3 GB), so the version below is pinned in
# one place (tests/style_consistency_tests/test_shared_weights_pins.py).
#
# The copy is complete when all 15 model files are present. Download it again
# if extraction was incomplete or files have since been deleted.
# .params_complete records a verified copy, and is trusted only with its files.
# Concurrent setups (any of those toolkits, on any node) take turns under
# proto_with_lock. One downloads and extracts while the others wait.
#
# Example:
#   proto_ensure_af2_params
#   echo "AF2 params at: $AF2_PARAMS_DIR"
#
# Reference: tools/structure_prediction/alphafold2/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_ensure_af2_params() {
    proto_resolve_weights_dir alphafold2
    AF2_PARAMS_DIR="${WEIGHTS_DIR}/params"
    mkdir -p "$AF2_PARAMS_DIR"

    _proto_af2_params_complete() {
        local model variant
        for model in 1 2 3 4 5; do
            for variant in "" "_ptm" "_multimer_v3"; do
                [ -s "${AF2_PARAMS_DIR}/params_model_${model}${variant}.npz" ] || return 1
            done
        done
    }

    # A complete copy needs no lock, so read-only caches keep working
    if [ -f "${AF2_PARAMS_DIR}/.params_complete" ] && _proto_af2_params_complete; then
        echo "AlphaFold2 parameters already present at ${AF2_PARAMS_DIR}"
        return 0
    fi
    proto_with_lock --progress "$AF2_PARAMS_DIR" "${WEIGHTS_DIR}/.params.extract.lock" _proto_af2_params_fetch
}

_proto_af2_params_fetch() {
    if _proto_af2_params_complete; then
        touch "${AF2_PARAMS_DIR}/.params_complete"
        echo "AlphaFold2 parameters already present at ${AF2_PARAMS_DIR}"
        return 0
    fi

    echo "Downloading AlphaFold2 parameters (~5.3 GB) into ${AF2_PARAMS_DIR}..."
    # No --retry: a retry mid-stream would feed tar a restarted archive
    if ! (set -o pipefail
        curl -fsSL --speed-limit 1 --speed-time "${PROTO_DOWNLOAD_STALL_SECONDS:-300}" \
            "${_PROTO_AF2_PARAMS_URL:-https://storage.googleapis.com/alphafold/alphafold_params_2022-12-06.tar}" \
            | tar x -C "$AF2_PARAMS_DIR"); then
        echo "ERROR: AlphaFold2 parameter download into ${AF2_PARAMS_DIR} failed" >&2
        return 1
    fi
    if ! _proto_af2_params_complete; then
        echo "ERROR: AlphaFold2 parameter download into ${AF2_PARAMS_DIR} is incomplete" >&2
        return 1
    fi
    touch "${AF2_PARAMS_DIR}/.params_complete"
}



# ---------------------------------------------------------------------------
# proto_ensure_chai1_weights
#
# Stage Chai-1's weights into the chai1 toolkit's weights directory and set
# CHAI1_WEIGHTS_DIR to it. chai1 and germinal both point CHAI_DOWNLOADS_DIR there,
# so chai_lab does not use its built-in downloader. Every file is
# sha256-pinned, so both toolkits load exactly the same weights.
#
# Example:
#   proto_ensure_chai1_weights
#   echo "Chai-1 weights at: $CHAI1_WEIGHTS_DIR"
#
# Reference: tools/structure_prediction/chai1/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_ensure_chai1_weights() {
    proto_resolve_weights_dir chai1
    CHAI1_WEIGHTS_DIR="$WEIGHTS_DIR"
    local HF_BASE CHAI_ASSETS COMPONENT

    # The model components come from Chai Discovery's HuggingFace repo, pinned to a commit. These
    # match chai_lab's own downloads byte for byte; the digests are the files' HuggingFace LFS ids.
    HF_BASE="https://huggingface.co/chaidiscovery/chai-1/resolve/9e998997951bbc1680f83939be7f0f4ef16187b2"
    local -A COMPONENT_SHA256=(
        ["feature_embedding.pt"]="58600fb282827ee105b4bf33845c2eb2dce2a7d2ba7582951f76c9290c66c019"
        ["bond_loss_input_proj.pt"]="98f3b2e415d11e460a684cdbfc213ca80447308022b1953cc5326ad468948851"
        ["token_embedder.pt"]="60cada19fd9c77d8298131a00368d162b6bc7d3c836dd36c715db04d21f7bbde"
        ["trunk.pt"]="b7a08e104455f76491088a5eeaea9bb95a08168c48969b0b892971346e51ccbc"
        ["diffusion_module.pt"]="bd77cf4095ad6b8a4eae7e390d01d24be1ebd819922ca3f28e8744f9945c9cad"
        ["confidence_head.pt"]="82a4ac9f934fdd0e73870150f508cecbe010c1383234bdadcaa70d57323deb6b"
    )
    mkdir -p "${CHAI1_WEIGHTS_DIR}/models_v2" "${CHAI1_WEIGHTS_DIR}/esm"
    for COMPONENT in "${!COMPONENT_SHA256[@]}"; do
        proto_download_verified \
            "${HF_BASE}/${COMPONENT}" \
            "${CHAI1_WEIGHTS_DIR}/models_v2/${COMPONENT}" \
            "${COMPONENT_SHA256[$COMPONENT]}"
    done

    # The ligand conformer cache and the traced ESM2 encoder are published only on Chai's CDN.
    CHAI_ASSETS="https://chaiassets.com/chai1-inference-depencencies"
    proto_download_verified \
        "${CHAI_ASSETS}/conformers_v1.apkl" \
        "${CHAI1_WEIGHTS_DIR}/conformers_v1.apkl" \
        "f2161256b565bbd84198da8b3e3d3978ae2f179f778d0995cd135c4c0c57c41f"
    proto_download_verified \
        "${CHAI_ASSETS}/esm2/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt" \
        "${CHAI1_WEIGHTS_DIR}/esm/traced_sdpa_esm2_t36_3B_UR50D_fp16.pt" \
        "074673b97e1c1ff9c3cf949294749dd446ad1c83cee50a466b4841bb4d89c27a"
}


# ---------------------------------------------------------------------------
# proto_check_gated_hf_repo <repo_id> <license_url> [probe_file]
#
# Validate access to a gated HuggingFace repository. Discovers HF tokens
# from env vars, token file, and git-credentials. Exits with a clear error
# message if access is denied.
#
# The probe file must be gated. HuggingFace serves a gated repo's README.md
# (and often its LICENSE) to anyone, so probing those passes without a token
# or accepted terms. The default .gitattributes exists in every repo and is
# gated along with the weights.
#
# Example:
#   proto_check_gated_hf_repo \
#       "google/alphagenome-all-folds" \
#       "https://huggingface.co/google/alphagenome-all-folds"
#
# Reference: tools/sequence_scoring/alphagenome/standalone/setup.sh
# ---------------------------------------------------------------------------
proto_check_gated_hf_repo() {
    local repo_id="$1"
    local license_url="$2"
    local probe_file="${3:-.gitattributes}"

    local hf_token="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
    if [ -z "$hf_token" ] && [ -f "$HOME/.cache/huggingface/token" ]; then
        hf_token="$(cat "$HOME/.cache/huggingface/token")"
    fi
    if [ -z "$hf_token" ] && [ -f "$HOME/.git-credentials" ]; then
        hf_token="$(grep -oP 'https?://[^:]+:\Khf_[^@]+(?=@huggingface\.co)' \
            "$HOME/.git-credentials" 2>/dev/null | head -1)" || true
    fi

    # -L follows HF's 307 redirect (resolve/main -> resolve-cache CDN). Without it
    # the probe sees 307 and a valid, authorized token is wrongly rejected.
    local http_code
    if [ -n "$hf_token" ]; then
        http_code=$(curl -sL -o /dev/null -w "%{http_code}" \
            -H "Authorization: Bearer ${hf_token}" \
            "https://huggingface.co/${repo_id}/resolve/main/${probe_file}")
    else
        http_code=$(curl -sL -o /dev/null -w "%{http_code}" \
            "https://huggingface.co/${repo_id}/resolve/main/${probe_file}")
    fi

    if [ "$http_code" != "200" ]; then
        local reason
        local token_state
        if [ -n "$hf_token" ]; then
            token_state="present"
        else
            token_state="missing"
        fi
        case "$http_code" in
            401)
                if [ "$token_state" = "present" ]; then
                    reason="unauthorized — token present but rejected (expired/revoked); regenerate at https://huggingface.co/settings/tokens, and accept the terms at ${license_url} if you have not already"
                else
                    reason="unauthorized — no HF_TOKEN found; set HF_TOKEN (or run 'hf auth login'), and accept the terms at ${license_url} if you have not already"
                fi
                ;;
            403)
                if [ "$token_state" = "present" ]; then
                    reason="forbidden — token present but license not accepted; accept at ${license_url}"
                else
                    reason="forbidden — no HF_TOKEN found and license not accepted; set HF_TOKEN AND accept license at ${license_url}"
                fi
                ;;
            404) reason="repo or file not found" ;;
            429) reason="rate limited" ;;
            000|"") reason="curl could not reach huggingface.co (network/DNS failure)" ;;
            *)   reason="HTTP ${http_code} (token=${token_state})" ;;
        esac
        echo "ERROR: HuggingFace gated-repo check for '${repo_id}/${probe_file}' failed: ${reason}" >&2
        exit 1
    fi
}
