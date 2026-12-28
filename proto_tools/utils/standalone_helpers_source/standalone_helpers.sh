#!/bin/bash
# ============================================================================
# Shared shell helper functions for tool standalone setup scripts.
#
# The parent makes this directory available on each tool subprocess's PATH
# alongside the standalone_helpers/ Python package on PYTHONPATH. This file
# sources the helpers in shell/, one file per topic; edit them there.
#
# Usage in setup.sh:
#   source standalone_helpers.sh
#
# Available functions:
#   shell/compute.sh
#     proto_install_pytorch [torch_spec]
#     proto_torch_spec <torch_spec>          -> prints the spec to install
#     proto_uv_override_file <requirement>... -> prints an overrides file path
#     proto_install_jax [TOOL_PREFIX]
#   shell/cuda.sh
#     proto_install_cuda_toolkit [constraint] [--no-cudnn] [extra_packages...]
#     proto_cuda_build_env
#     proto_use_cuda_env_ptxas
#   shell/builds.sh
#     proto_install_mkdssp <link>
#     proto_build_dalphaball <dest>
#     proto_ensure_git_checkout <url> <dir> <commit>
#     proto_install_binary <toolkit>
#   shell/weights.sh
#     proto_resolve_weights_dir <toolkit>     -> sets $WEIGHTS_DIR
#     proto_ensure_af2_params                 -> sets $AF2_PARAMS_DIR
#     proto_ensure_chai1_weights              -> sets $CHAI1_WEIGHTS_DIR
#     proto_check_gated_hf_repo <repo_id> <license_url> [probe_file]
#   shell/downloads.sh
#     proto_download_gdrive <file_id> <dest>
#     proto_sha256 <path>
#     proto_with_lock [--progress <path>] <lock_file> <command> [args...]
#     proto_download_verified <url> <dest> <sha256>
#     proto_is_truncated_zip <path>
#     proto_download <url> <dest>
#     proto_record_files <dir> [marker]
#     proto_recorded_files_complete <dir> [marker]
#     proto_download_archive <url> <dest_dir> [tar_flags...]
# ============================================================================

_proto_shell_helpers="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/shell"
for _proto_helper_file in compute cuda builds weights downloads; do
    # shellcheck source=/dev/null
    source "$_proto_shell_helpers/$_proto_helper_file.sh"
done
unset _proto_shell_helpers _proto_helper_file
