"""AbLang scoring tool."""

import logging
from typing import Any, ClassVar, Literal

from proto_tools.entities.antibody import Antibody
from proto_tools.tools.masked_models.ablang.ablang_embeddings import _resolve_model_choice
from proto_tools.tools.masked_models.shared_data_models import (
    MaskedModelScoringConfig,
    MaskedModelScoringMetrics,
    MaskedModelScoringOutput,
)
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import ConfigField
from proto_tools.utils.base_config import BaseConfig
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import BaseToolInput, InputField, MetricSpec

logger = logging.getLogger(__name__)


# ============================================================================
# Data Models
# ============================================================================
class AbLangScoringInput(BaseToolInput):
    """Input for AbLang antibody sequence scoring.

    Attributes:
        antibodies (list[Antibody]): Antibody sequence(s) to score.
    """

    antibodies: list[Antibody] = InputField(
        title="Antibodies",
        description="Antibody sequence(s) to score.",
        min_length=1,
    )


class AbLangScoringMetrics(MaskedModelScoringMetrics):
    """Per-sequence AbLang scores, whose metrics depend on ``scoring_mode``.

    The two modes emit disjoint metrics, so neither set is always available. Masked
    scoring reports a true pseudo-log-likelihood and the three quantities derived from
    it; single-pass scoring reports only ``confidence``, which is not a likelihood and
    from which perplexity cannot be recovered.

    Metrics documented in ``metric_spec``:
        log_likelihood (float): Sum of per-position log-likelihoods. Masked mode only.
        avg_log_likelihood (float): Mean per-position log-likelihood. Masked mode only.
        perplexity (float): ``exp(-avg_log_likelihood)``. Masked mode only.
        confidence (float): Mean log-probability of the sequence scored in one pass with
            nothing masked. Confidence mode only.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        **{
            name: {**spec, "availability": "pseudo_log_likelihood mode only"}
            for name, spec in MaskedModelScoringMetrics.metric_spec.items()
        },
        "confidence": {
            "description": (
                "Mean log-probability of the sequence in a single unmasked pass. "
                "Inflated relative to the masked score, so compare only against other confidence scores."
            ),
            "availability": "confidence mode only",
            "type": "float",
            "min": None,
            "max": 0.0,
            "better_values_are": "higher",
        },
    }

    @classmethod
    def primary_metric_for(cls, _inputs: BaseToolInput, config: BaseConfig) -> str | None:
        """Return the headline metric for the scoring mode this run used.

        Args:
            _inputs (BaseToolInput): The run's antibodies. Unused; the mode decides.
            config (BaseConfig): The run's config, read for ``scoring_mode``.

        Returns:
            str | None: ``"confidence"`` in confidence mode, otherwise ``"perplexity"``.
        """
        mode = getattr(config, "scoring_mode", None)
        return "confidence" if mode == "confidence" else "perplexity"


# Output:
AbLangScoringOutput = MaskedModelScoringOutput


class AbLangScoringConfig(MaskedModelScoringConfig):
    """Configuration for AbLang antibody sequence scoring.

    Computes pseudo-log-likelihood scores by masking each position individually
    and computing P(x_i | x_{-i}). The model variant is selected automatically
    based on which chains are provided on each ``Antibody``.

    Attributes:
        batch_size (int): Number of sequences per forward pass.
        device (str): Device to run on.
        return_logits (bool): Include per-position logits in the output (large; disable to
            save memory). Triggers a second ``likelihood``-mode forward pass per batch.
        scoring_mode (Literal["pseudo_log_likelihood", "confidence"]): Scoring method.
            ``"pseudo_log_likelihood"`` masks each position individually (accurate, O(L) passes);
            ``"confidence"`` is a single-pass confidence proxy (faster, less accurate).
    """

    scoring_mode: Literal["pseudo_log_likelihood", "confidence"] = ConfigField(
        title="Scoring Mode",
        default="pseudo_log_likelihood",
        description="Per-position masked PLL (accurate, O(L) passes) vs single-pass confidence proxy",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> AbLangScoringInput:
    """Minimal valid input for testing and examples."""
    return AbLangScoringInput(antibodies=[Antibody(heavy_chain="EVQLVESGGGLVQPGG")])


@tool(
    key="ablang-score",
    label="AbLang Scoring",
    category="masked_models",
    input_class=AbLangScoringInput,
    config_class=AbLangScoringConfig,
    output_class=AbLangScoringOutput,
    metrics_class=AbLangScoringMetrics,
    description="Score antibody sequences using AbLang language model",
    uses_gpu=True,
    example_input=example_input,
    iterable_input_fields=["antibodies"],
    iterable_output_field="scores",
    max_chunk_size=32,
    cacheable=True,
)
def run_ablang_score(
    inputs: AbLangScoringInput,
    config: AbLangScoringConfig,
    instance: Any = None,
) -> AbLangScoringOutput:
    """Score antibody sequences using AbLang language model."""
    sequences = [ab.to_sequence() for ab in inputs.antibodies]
    model_choice = _resolve_model_choice(inputs.antibodies)
    logger.debug("Using local venv for AbLang scoring: %s", model_choice)
    # Run inference in the toolkit's isolated environment.
    result = ToolInstance.dispatch(
        "ablang",
        {
            "operation": "score",
            "sequences": sequences,
            "batch_size": config.batch_size,
            "model_choice": model_choice,
            "device": config.device,
            "verbose": config.verbose,
            "scoring_mode": config.scoring_mode,
            "return_logits": config.return_logits,
        },
        instance=instance,
        config=config,
    )

    logits_per_seq = result.get("logits")
    vocab = result.get("vocab")
    sequence_scores: list[MaskedModelScoringMetrics] = [
        AbLangScoringMetrics(
            **metrics,
            logits=logits_per_seq[i] if logits_per_seq is not None else None,
            vocab=vocab,
        )
        for i, metrics in enumerate(result["metrics"])
    ]

    return AbLangScoringOutput(scores=sequence_scores)
