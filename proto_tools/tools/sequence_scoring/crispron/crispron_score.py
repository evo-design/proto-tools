"""CRISPRon SpCas9 on-target guide efficiency scoring."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, InputField
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

CRISPRON_MODEL = "CRISPRon 1.0 (Xiang et al. 2021), six-model ensemble"


# ============================================================================
# Data Models
# ============================================================================
# Input:
class CRISPRonScoreInput(BaseToolInput):
    """Thirty-nucleotide SpCas9 target contexts to score.

    Attributes:
        sequences (list[str]): Contexts arranged as 4-nt upstream flank,
            20-nt protospacer, 3-nt NGG PAM, and 3-nt downstream flank.
    """

    sequences: list[str] = InputField(
        title="Target Contexts",
        description="30-nt DNA contexts: 4-nt flank + 20-nt protospacer + NGG PAM + 3-nt flank",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single context to a one-item batch."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return list(value)
        raise ValueError("sequences must be a context or a list of contexts")

    @field_validator("sequences")
    @classmethod
    def _validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, read U as T, and check the 30-nt layout and the NGG PAM at positions 25-27."""
        normalized = []
        for index, sequence in enumerate(sequences):
            context = sequence.upper().replace("U", "T")
            if len(context) != 30:
                raise ValueError(f"sequences[{index}] must be exactly 30 nt; got {len(context)}")
            invalid = sorted(set(context) - set("ACGT"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains non-canonical bases: {invalid}")
            if context[25:27] != "GG":
                raise ValueError(f"sequences[{index}] must contain an NGG PAM at positions 25-27")
            normalized.append(context)
        return normalized


# Config:
class CRISPRonScoreConfig(BaseConfig):
    """CRISPRon has no tunable settings; the published six-model ensemble is fixed."""


class CRISPRonMetrics(Metrics):
    """Predicted CRISPRon guide efficiency."""

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "score": {
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "description": "Predicted indel frequency (%) at the target; not clipped to 0-100.",
            "better_values_are": "higher",
        }
    }
    primary_metric: str | None = Field(default="score", title="Primary Metric", description="Primary ranking metric")
    score: float = Field(title="Score", description="Predicted indel frequency (%) at the target")


class CRISPRonScoreResult(BaseModel):
    """One scored target context.

    Attributes:
        sequence (str): Scored 30-nt context.
        protospacer (str): Positions 5-24 of the context.
        pam (str): Positions 25-27 of the context.
        binding_energy (float): CRISPRoff gRNA-target binding energy (delta G_B, kcal/mol), the model's
            second input.
        metrics (CRISPRonMetrics): Predicted efficiency.
    """

    sequence: str = Field(title="Target Context", description="Scored 30-nt target context")
    protospacer: str = Field(title="Protospacer", description="20-nt guide protospacer")
    pam: str = Field(title="PAM", description="Three-nucleotide NGG PAM")
    binding_energy: float = Field(
        title="Binding Energy", description="CRISPRoff gRNA-target binding energy delta G_B (kcal/mol)"
    )
    metrics: CRISPRonMetrics = Field(title="Metrics", description="CRISPRon efficiency metrics")


# Output:
class CRISPRonScoreOutput(BaseToolOutput):
    """Batch of CRISPRon efficiency predictions.

    Attributes:
        results (list[CRISPRonScoreResult]): Per-context predictions, in input order.
        model_name (str): Model that produced the scores.
    """

    results: list[CRISPRonScoreResult] = Field(title="Results", description="Per-context predictions")
    model_name: str = Field(title="Model Name", description="Model that produced the scores")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[CRISPRonScoreResult]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "json"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export results as JSON or a flat CSV table."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["sequence", "protospacer", "pam", "binding_energy", "score", "model_name"])
                for result in self.results:
                    writer.writerow(
                        [
                            result.sequence,
                            result.protospacer,
                            result.pam,
                            result.binding_energy,
                            result.metrics.score,
                            self.model_name,
                        ]
                    )
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> CRISPRonScoreInput:
    """Return the two target contexts from the CRISPRon README example."""
    return CRISPRonScoreInput(sequences=["TGAACTTGAAAAGCAAAAAGAAACTGGCCA", "GTCAGTAGCATTTCTTCGAAAGTATGGCCA"])


@tool(
    key="crispron-score",
    label="CRISPRon On-Target Score",
    category="sequence_scoring",
    input_class=CRISPRonScoreInput,
    config_class=CRISPRonScoreConfig,
    output_class=CRISPRonScoreOutput,
    metrics_class=CRISPRonMetrics,
    description="Predict SpCas9 guide efficiency (indel frequency) with CRISPRon",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=10000,
    cacheable=True,
)
def run_crispron_score(
    inputs: CRISPRonScoreInput, config: CRISPRonScoreConfig, instance: Any = None
) -> CRISPRonScoreOutput:
    """Score SpCas9 target contexts with the published CRISPRon ensemble.

    Each context's binding energy (delta G_B) is computed with the CRISPRoff 1.1.2
    energy model, then the one-hot context and delta G_B go through the six
    CRISPRon networks, whose outputs are averaged.

    Args:
        inputs (CRISPRonScoreInput): 30-nt target contexts with an NGG PAM.
        config (CRISPRonScoreConfig): Execution settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        CRISPRonScoreOutput: Predicted indel frequency and delta G_B per context, in input order.

    Examples:
        >>> result = run_crispron_score(example_input(), CRISPRonScoreConfig())
        >>> result.results[0].protospacer
        'CTTGAAAAGCAAAAAGAAAC'
    """
    logger.debug("Scoring %d SpCas9 contexts with CRISPRon", len(inputs.sequences))
    payload = ToolInstance.dispatch(
        "crispron",
        {"sequences": inputs.sequences, "device": "cpu"},
        instance=instance,
        config=config,
    )
    scores, energies = payload["scores"], payload["binding_energies"]
    if len(scores) != len(inputs.sequences) or len(energies) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} CRISPRon scores and energies, got {len(scores)}")
    return CRISPRonScoreOutput(
        results=[
            CRISPRonScoreResult(
                sequence=sequence,
                protospacer=sequence[4:24],
                pam=sequence[24:27],
                binding_energy=float(energy),
                metrics=CRISPRonMetrics(score=float(score)),
            )
            for sequence, score, energy in zip(inputs.sequences, scores, energies, strict=True)
        ],
        model_name=CRISPRON_MODEL,
    )
