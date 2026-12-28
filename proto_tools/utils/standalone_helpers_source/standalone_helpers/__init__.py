"""proto_tools/utils/standalone_helpers_source/standalone_helpers/__init__.py.

Shared helpers published to each tool subprocess on ``PYTHONPATH`` at launch.

This package provides common utilities that standalone scripts need but cannot
import from the main ``proto_tools`` package (due to environment isolation).

This directory is the only copy; edits here take effect on the next tool
invocation, with no environment rebuild.

Inside tool standalone directories, helpers can be imported either via the
package entry point::

    from standalone_helpers import get_subprocess_device_env, set_torch_seed
    from standalone_helpers import get_logger

or from specific submodules::

    from standalone_helpers.seeding import set_torch_seed
    from standalone_helpers.compression import compress_array

``_build_subprocess_env`` publishes this directory to the subprocess; the
bootstrap then promotes it to ``sys.path[0]`` so it outranks any stale copy an
older proto-tools left in a tool's ``standalone/`` dir.
"""

import os

# Bridge install must happen before any submodule's module-level get_logger call so their loggers are ProtoLogger instances.
from .proto_logging import StatusCounter, get_logger, install

# Gated on TOOL_VENV_PATH so parent-side imports of this package don't attach the bridge to the parent's logger tree.
if os.environ.get("TOOL_VENV_PATH"):
    install()

from .completeness import (
    COMPLETE_MARKER,
    ensure_complete,
    list_files,
    missing_files,
    missing_recorded_files,
    record_files,
)
from .compression import (
    _COMPRESS_MIN_SIZE,
    _COMPRESSED_ARRAY_SENTINEL,
    compress_array,
    is_compressed_array,
)
from .containers import (
    ContainerRuntime,
    ResolvedExecutable,
    resolve_container_runtime,
    resolve_executable,
)
from .device import (
    _apply_jax_subprocess_env,
    _parse_cuda_indices,
    device_kind,
    empty_cache,
    get_subprocess_device_env,
    gpu_shares_system_memory,
    move_model_to_device,
    resolve_jax_device,
    set_current_cuda_device,
)
from .memory import get_jax_memory_stats, get_pytorch_memory_stats
from .msa_usage import count_a3m_rows, report_msa_rows_loaded
from .oom import GpuOutOfMemoryError, is_gpu_oom, oom_guard, raise_oom, release_gpu_memory
from .page_cache import warm_weights
from .recovery import is_checkpoint_corruption_error, retry_on_checkpoint_corruption

# ``iterative_sampling`` is not re-exported: it imports torch at module level, so keeping it off the package init lets torch-less envs (CI) import this package. Standalones import the submodule directly.
from .scoring import log_likelihood_metrics
from .seeding import (
    get_random_int,
    set_jax_seed,
    set_torch_seed,
)
from .serialization import serialize_output
from .subprocess_utils import run_teed
from .vocabulary import (
    AMINO_ACIDS_LIST,
    DNA_NUCLEOTIDES,
    RNA_NUCLEOTIDES,
    gather_indices,
)
from .weights import (
    download_archive,
    download_weights,
    export_weights_dir,
    file_digest,
    file_lock,
    link_to_cache,
    redact_url,
    require_weights_dir,
    resolve_weights_dir,
)

__all__ = [
    # logging
    "get_logger",
    "StatusCounter",
    # compression
    "_COMPRESS_MIN_SIZE",
    "_COMPRESSED_ARRAY_SENTINEL",
    "compress_array",
    "is_compressed_array",
    # container execution
    "ContainerRuntime",
    "ResolvedExecutable",
    "resolve_container_runtime",
    "resolve_executable",
    # device
    "_apply_jax_subprocess_env",
    "_parse_cuda_indices",
    "device_kind",
    "empty_cache",
    "get_subprocess_device_env",
    "gpu_shares_system_memory",
    "move_model_to_device",
    "set_current_cuda_device",
    "resolve_jax_device",
    # memory
    "get_jax_memory_stats",
    "get_pytorch_memory_stats",
    # msa usage
    "count_a3m_rows",
    "report_msa_rows_loaded",
    # oom
    "GpuOutOfMemoryError",
    "is_gpu_oom",
    "oom_guard",
    "raise_oom",
    "release_gpu_memory",
    # page cache
    "warm_weights",
    # checkpoint recovery
    "is_checkpoint_corruption_error",
    "retry_on_checkpoint_corruption",
    # scoring
    "log_likelihood_metrics",
    # seeding
    "get_random_int",
    "set_jax_seed",
    "set_torch_seed",
    # serialization
    "serialize_output",
    # vocabulary
    "AMINO_ACIDS_LIST",
    "DNA_NUCLEOTIDES",
    "RNA_NUCLEOTIDES",
    "gather_indices",
    # subprocess
    "run_teed",
    # completeness
    "COMPLETE_MARKER",
    "ensure_complete",
    "list_files",
    "missing_files",
    "missing_recorded_files",
    "record_files",
    # weights
    "download_archive",
    "download_weights",
    "export_weights_dir",
    "file_digest",
    "file_lock",
    "link_to_cache",
    "redact_url",
    "require_weights_dir",
    "resolve_weights_dir",
]
