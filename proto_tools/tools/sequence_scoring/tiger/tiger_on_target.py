"""Score every Cas13d guide tiling an RNA target with TIGER (Wessels et al., 2024)."""

import csv
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, InputField, ToolInstance

logger = logging.getLogger(__name__)

# Upstream tiger.py: a 23-nt guide whose target site is read with 3 nt of 5' context.
TIGER_GUIDE_LENGTH = 23
TIGER_TARGET_CONTEXT = 26


# ============================================================================
# Data Models
# ============================================================================
# Input:
class TigerOnTargetInput(BaseToolInput):
    """Target RNAs to tile with Cas13d guides.

    Attributes:
        sequences (list[str]): Target transcripts written 5' to 3' in the sense
            orientation, over A/C/G/T (U is read as T), at least 26 nt long.
    """

    sequences: list[str] = InputField(
        title="Target Transcripts",
        description="Target RNAs, sense strand 5' to 3' (A/C/G/T; U read as T), at least 26 nt",
        min_length=1,
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def normalize_list(cls, value: Any) -> list[Any]:
        """Normalize a single transcript to a one-item batch."""
        if isinstance(value, str):
            return [value]
        if isinstance(value, list):
            return list(value)
        raise ValueError("sequences must be a transcript or a list of transcripts")

    @field_validator("sequences")
    @classmethod
    def validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Uppercase, convert U to T, and require A/C/G/T transcripts of at least 26 nt."""
        normalized = []
        for index, sequence in enumerate(sequences):
            transcript = sequence.strip().upper().replace("U", "T")
            invalid = sorted(set(transcript) - set("ACGT"))
            if invalid:
                raise ValueError(f"sequences[{index}] contains characters outside A/C/G/T/U: {invalid}")
            if len(transcript) < TIGER_TARGET_CONTEXT:
                raise ValueError(f"sequences[{index}] is {len(transcript)} nt; TIGER needs at least 26 nt")
            normalized.append(transcript)
        return normalized

    def __len__(self) -> int:
        return len(self.sequences)


# Config:
class TigerOnTargetConfig(BaseConfig):
    """TIGER on-target configuration (the upstream on-target path has no user parameters)."""


# Output:
class TigerGuide(BaseModel):
    """One Cas13d guide and its predicted activity.

    Attributes:
        position (int): 1-indexed start of the 23-nt target site in the transcript.
        target_site (str): The 23-nt target site (sense strand).
        guide (str): The 23-nt spacer, 5' to 3', reverse complementary to the target site.
        lfc_estimate (float): Calibrated predicted log fold change of the target (more negative is stronger).
        guide_score (float): TIGER guide score in [0, 1]; higher predicts stronger knockdown.
    """

    position: int = Field(title="Position", description="1-indexed start of the 23-nt target site")
    target_site: str = Field(title="Target Site", description="23-nt target site on the sense strand")
    guide: str = Field(title="Guide", description="23-nt spacer 5'->3', reverse complement of the target site")
    lfc_estimate: float = Field(
        title="LFC Estimate", description="Calibrated predicted target log fold change; more negative is stronger"
    )
    guide_score: float = Field(
        title="Guide Score", description="TIGER guide score in [0, 1]; higher predicts stronger knockdown"
    )


class TigerTranscriptGuides(BaseModel):
    """All guides tiling one transcript.

    Attributes:
        sequence (str): The tiled transcript (uppercase, T for U).
        guides (list[TigerGuide]): One guide per target site, in transcript order.
    """

    sequence: str = Field(title="Transcript", description="Tiled transcript (uppercase, T for U)")
    guides: list[TigerGuide] = Field(title="Guides", description="One guide per target site, in transcript order")


class TigerOnTargetOutput(BaseToolOutput):
    """TIGER on-target predictions.

    Attributes:
        results (list[TigerTranscriptGuides]): One entry per input transcript, in input order.
    """

    results: list[TigerTranscriptGuides] = Field(title="Results", description="Per-transcript guide predictions")

    def __len__(self) -> int:
        return len(self.results)

    def __iter__(self) -> Iterator[TigerTranscriptGuides]:  # type: ignore[override]
        return iter(self.results)

    @property
    def output_format_options(self) -> list[str]:
        """Return supported export formats."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default export format."""
        return "csv"

    def _export_output(self, export_path: Path | str, file_format: str) -> None:
        """Export guides as JSON, or as a CSV with one row per guide."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format == "csv":
            with open(path, "w", newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(["transcript_index", "position", "target_site", "guide", "lfc_estimate", "guide_score"])
                for index, result in enumerate(self.results):
                    for g in result.guides:
                        writer.writerow([index, g.position, g.target_site, g.guide, g.lfc_estimate, g.guide_score])
            return
        raise ValueError(f"Unsupported format: {file_format}")


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> TigerOnTargetInput:
    """Return upstream's built-in test case: the first 50 nt of the EIF3B-003 CDS."""
    return TigerOnTargetInput(sequences=["ATGCAGGACGCGGAGAACGTGGCGGTGCCCGAGGCGGCCGAGGAGCGCGC"])


@tool(
    key="tiger-on-target",
    local_only=(
        "tiger-on-target runs a user-staged copy of TIGER, whose single-user NYGC license forbids putting "
        "it on a server that others can access. Run locally with device='cpu'."
    ),
    label="TIGER Cas13d Guide Activity",
    category="sequence_scoring",
    input_class=TigerOnTargetInput,
    config_class=TigerOnTargetConfig,
    output_class=TigerOnTargetOutput,
    description="Predict on-target knockdown activity of every RfxCas13d guide tiling an RNA with TIGER",
    uses_gpu=False,
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=50,
    cacheable=True,
)
def run_tiger_on_target(
    inputs: TigerOnTargetInput,
    config: TigerOnTargetConfig,
    instance: Any = None,
) -> TigerOnTargetOutput:
    """Tile each transcript with 23-nt Cas13d guides and score them with TIGER.

    Args:
        inputs (TigerOnTargetInput): Target transcripts.
        config (TigerOnTargetConfig): TIGER configuration.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        TigerOnTargetOutput: For each transcript, one guide per 23-nt target site that
            has 3 nt of upstream context, with its calibrated LFC estimate and guide score.

    Example:
        >>> result = run_tiger_on_target(TigerOnTargetInput(sequences=["ATGCAGGACGCGGAGAACGTGGCGGTGCCCGAGG"]))
        >>> best = max(result.results[0].guides, key=lambda g: g.guide_score)
    """
    logger.debug("Using standalone venv for TIGER on-target scoring")
    payload = ToolInstance.dispatch(
        "tiger",
        {"operation": "on_target", "sequences": inputs.sequences, "device": "cpu"},
        instance=instance,
        config=config,
    )
    records = payload["results"]
    if len(records) != len(inputs.sequences):
        raise ValueError(f"Expected {len(inputs.sequences)} TIGER results, got {len(records)}")
    results = []
    for sequence, guides in zip(inputs.sequences, records, strict=True):
        expected = len(sequence) - TIGER_TARGET_CONTEXT + 1
        if len(guides) != expected:
            raise ValueError(f"TIGER returned {len(guides)} guides for a {len(sequence)}-nt transcript, not {expected}")
        results.append(TigerTranscriptGuides(sequence=sequence, guides=[TigerGuide(**guide) for guide in guides]))
    return TigerOnTargetOutput(results=results, metadata={"num_transcripts": len(results)})
