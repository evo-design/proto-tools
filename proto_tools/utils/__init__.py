"""Shared utilities for proto_tools.

Config, helpers, sequence validation, I/O, caching, env management, device, logging.
"""

from proto_tools.utils.auth import require_hf_token
from proto_tools.utils.base_config import (
    BaseConfig,
    ConfigField,
    GPUToolConfig,
    PerBackend,
    refuse_incompatible_inputs,
    refuse_invalid_inputs,
    run_preprocess,
)
from proto_tools.utils.canonical_metrics import (
    confidence_metric,
    count_metric,
    distance_metric,
    energy_metric,
    percentage_metric,
)
from proto_tools.utils.chemistry import validate_smiles
from proto_tools.utils.deadlines import (
    DeadlineExceededError,
    RunStopped,
    check_deadline,
    deadline,
    expired,
    propagate,
    remaining,
    sleep_within_deadline,
    stop_scope,
    stopped,
)
from proto_tools.utils.device import (
    display_gpu_memory_usage,
    get_gpu_memory_info,
    get_gpu_process_memory,
    visible_gpus,
)
from proto_tools.utils.device_manager import SUPPORTED_DEVICE_PREFIXES, AllocationType, DeviceManager, OffloadStrategy
from proto_tools.utils.env_runner import run_in_env
from proto_tools.utils.export_names import build_export_name, sanitize_field
from proto_tools.utils.gradient.goals import (
    AtLeastGoal,
    AtMostGoal,
    ClippedLinearGoal,
    Goal,
    GoalDirection,
    MaximizeGoal,
    MinimizeGoal,
    RangeGoal,
    SigmoidGoal,
)
from proto_tools.utils.gradient.metadata import GradientMetadata, gradient_l2_norm, input_fingerprint
from proto_tools.utils.gradient.models import (
    BatchedNucleotideGradientInput,
    GradientConfig,
    GradientInput,
    GradientOutput,
    GradientResult,
    ProteinGradientInput,
    RelaxationConfig,
    attach_intrinsic_term,
    coerce_to_item_list,
)
from proto_tools.utils.gradient.objectives import (
    ComposableGradients,
    GoalsArgument,
    ObjectiveResult,
    TermContribution,
    TermKey,
    WeightsArgument,
    compose_gradients,
    compose_terms,
    resolve_goal,
)
from proto_tools.utils.gradient.terms import (
    DifferentiableTerm,
    GroupedTermCatalog,
    TermCatalog,
    TermGradient,
    resolve_terms,
)
from proto_tools.utils.http_session import (
    DeadlineAdapter,
    DeadlineRetry,
    ProviderUnavailableError,
    build_http_session,
    iter_content_within_deadline,
    raise_for_status_with_body,
    request_with_retry,
    user_agent_for,
)
from proto_tools.utils.interaction_models import (
    SequenceInteractionMap,
    SequenceInteractions,
    SequenceInteractionsOutput,
)
from proto_tools.utils.logging_config import get_logger, setup_logging
from proto_tools.utils.msa import extract_msa_sequences
from proto_tools.utils.outage import Outage, OutageError
from proto_tools.utils.polling import StatusExtractor, extract_text_status, poll_until_complete
from proto_tools.utils.progress import SPINNER_STYLES, SpinnerStyle, progress_bar, set_substatus
from proto_tools.utils.sequence import (
    DNA_NUCLEOTIDES,
    PROTEIN_AMINO_ACIDS,
    RNA_NUCLEOTIDES,
    AminoAcid,
    calculate_gc_content,
    detect_sequence_type,
    format_sequence_for_error,
    one_hot_protein_logits,
    resolve_sequence_ids,
    return_invalid_dna_chars,
    return_invalid_nucleotide_chars,
    return_invalid_protein_chars,
    return_invalid_rna_chars,
    validate_positions_list,
)
from proto_tools.utils.sequence_logits import (
    PROBABILITY_SUM_TOLERANCE,
    NucleotideSequenceLogits,
    ProteinSequenceLogits,
    SequenceLogits,
    iter_sequence_logits,
)
from proto_tools.utils.system_info import (
    capture_parent_env,
    capture_subprocess_env,
    clear_captured_env,
    collect_system_info,
    get_accelerator_info,
    get_captured_env,
    get_git_info,
    get_gpu_info,
    get_parent_process_env,
    get_platform_id,
    get_platform_info,
    resolve_num_threads,
)
from proto_tools.utils.tool_cache import ToolCache, clear_cache, clear_tool_cache, get_cache_info, has_cached_entries
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import (
    CANONICAL_UNITS,
    BaseToolInput,
    BaseToolOutput,
    InputField,
    MetricField,
    ToolExecutionError,
)
from proto_tools.utils.tool_pool import ToolPool

__all__ = [
    "SequenceInteractionMap",
    "SequenceInteractions",
    "SequenceInteractionsOutput",
    # Config
    "BaseConfig",
    "GPUToolConfig",
    "ConfigField",
    "PerBackend",
    "refuse_incompatible_inputs",
    "refuse_invalid_inputs",
    "run_preprocess",
    # System info
    "get_platform_info",
    "get_gpu_info",
    "get_accelerator_info",
    "get_parent_process_env",
    "get_platform_id",
    "get_git_info",
    "collect_system_info",
    "resolve_num_threads",
    # Environment capture
    "capture_parent_env",
    "capture_subprocess_env",
    "get_captured_env",
    "clear_captured_env",
    # Helpers & sequence validation
    "require_hf_token",
    "resolve_sequence_ids",
    "calculate_gc_content",
    "format_sequence_for_error",
    "detect_sequence_type",
    "one_hot_protein_logits",
    "return_invalid_dna_chars",
    "return_invalid_nucleotide_chars",
    "return_invalid_protein_chars",
    "return_invalid_rna_chars",
    "validate_positions_list",
    "validate_smiles",
    # Export filenames
    "build_export_name",
    "sanitize_field",
    "DNA_NUCLEOTIDES",
    "RNA_NUCLEOTIDES",
    "PROTEIN_AMINO_ACIDS",
    "AminoAcid",
    # Gradient goals and composition
    "AtLeastGoal",
    "AtMostGoal",
    "ClippedLinearGoal",
    "Goal",
    "GoalDirection",
    "ComposableGradients",
    "GoalsArgument",
    "MaximizeGoal",
    "MinimizeGoal",
    "ObjectiveResult",
    "RangeGoal",
    "SigmoidGoal",
    "TermContribution",
    "TermKey",
    "WeightsArgument",
    "compose_gradients",
    "compose_terms",
    "resolve_goal",
    # Gradient models
    "BatchedNucleotideGradientInput",
    "DifferentiableTerm",
    "GradientConfig",
    "GradientInput",
    "GradientOutput",
    "GradientMetadata",
    "GradientResult",
    "GroupedTermCatalog",
    "TermCatalog",
    "TermGradient",
    "attach_intrinsic_term",
    "coerce_to_item_list",
    "gradient_l2_norm",
    "input_fingerprint",
    "resolve_terms",
    "ProteinGradientInput",
    "RelaxationConfig",
    # Relaxed sequence state
    "PROBABILITY_SUM_TOLERANCE",
    "NucleotideSequenceLogits",
    "ProteinSequenceLogits",
    "SequenceLogits",
    "iter_sequence_logits",
    # MSA
    "extract_msa_sequences",
    # I/O
    "BaseToolInput",
    "BaseToolOutput",
    "InputField",
    "ToolExecutionError",
    # Metrics
    "MetricField",
    "CANONICAL_UNITS",
    "confidence_metric",
    "count_metric",
    "distance_metric",
    "energy_metric",
    "percentage_metric",
    "Outage",
    "OutageError",
    # Caching
    "clear_cache",
    "clear_tool_cache",
    "get_cache_info",
    "ToolCache",
    "has_cached_entries",
    # Tool instance management
    "ToolInstance",
    # Run code/scripts inside a tool's isolated environment
    "run_in_env",
    # Tool pool (parallel execution)
    "ToolPool",
    # Device
    "visible_gpus",
    "get_gpu_memory_info",
    "get_gpu_process_memory",
    "display_gpu_memory_usage",
    # Device management
    "AllocationType",
    "DeviceManager",
    "OffloadStrategy",
    "SUPPORTED_DEVICE_PREFIXES",
    # HTTP
    "DeadlineAdapter",
    "DeadlineRetry",
    "ProviderUnavailableError",
    "build_http_session",
    "iter_content_within_deadline",
    "raise_for_status_with_body",
    "request_with_retry",
    "user_agent_for",
    "extract_text_status",
    "poll_until_complete",
    "StatusExtractor",
    # Deadlines
    "DeadlineExceededError",
    "RunStopped",
    "check_deadline",
    "deadline",
    "expired",
    "propagate",
    "remaining",
    "sleep_within_deadline",
    "stop_scope",
    "stopped",
    # Logging
    "get_logger",
    "setup_logging",
    # Progress
    "progress_bar",
    "set_substatus",
    "SpinnerStyle",
    "SPINNER_STYLES",
]
