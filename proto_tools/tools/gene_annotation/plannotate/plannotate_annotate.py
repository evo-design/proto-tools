"""Annotate engineered plasmids and other engineered DNA with pLannotate."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

_DNA_ALPHABET = frozenset("ACGTRYSWKMBDHVN")

# pUC19 (GenBank L09137, 2,686 bp), the high-copy cloning vector shipped with pLannotate.
_EXAMPLE_PLASMID = Path(__file__).parent / "examples" / "pUC19.fa"


# ============================================================================
# Data Models
# ============================================================================
class PlasmidFeature(BaseModel):
    """One feature pLannotate placed on a sequence.

    Attributes:
        name (str): Feature name, e.g. ``AmpR`` or ``lac promoter``.
        feature_id (str): ID of the matched database entry, e.g. ``AmpR_(2)``.
        type (str): Feature type, e.g. ``CDS``, ``promoter``, ``rep_origin``.
        description (str): Database description of the feature (may be empty).
        database (str): Source database: ``snapgene``, ``fpbase``, ``swissprot`` or ``Rfam``.
        start (int): Feature start on the input, 1-indexed. Greater than ``end`` when a
            feature on a circular sequence spans the origin.
        end (int): Feature end on the input, 1-indexed, inclusive.
        strand (Literal['+', '-']): Strand of the feature.
        percent_identity (float): Percent identity of the alignment to the database entry.
        percent_match (float): Percent of the database entry's length covered by the alignment.
        fragment (bool): Whether the hit covers only part of the database feature.
        evalue (float): Alignment E-value.
    """

    name: str = Field(title="Name", description="Feature name, e.g. AmpR or lac promoter")
    feature_id: str = Field(title="Feature ID", description="ID of the matched database entry")
    type: str = Field(title="Type", description="Feature type, e.g. CDS, promoter, rep_origin")
    description: str = Field(default="", title="Description", description="Database description of the feature")
    database: str = Field(title="Database", description="Source database: snapgene, fpbase, swissprot or Rfam")
    start: int = Field(title="Start", description="1-indexed start; > end for a feature spanning the origin")
    end: int = Field(title="End", description="1-indexed inclusive end")
    strand: Literal["+", "-"] = Field(title="Strand", description="Strand of the feature")
    percent_identity: float = Field(title="Percent Identity", description="Alignment percent identity")
    percent_match: float = Field(title="Percent Match", description="Percent of the database feature covered")
    fragment: bool = Field(title="Fragment", description="Whether only part of the database feature matched")
    evalue: float = Field(title="E-value", description="Alignment E-value")


class PlannotateSequenceResult(BaseModel):
    """pLannotate features for one input sequence, in pLannotate's order.

    Attributes:
        sequence_id (str): ID of the input sequence.
        features (list[PlasmidFeature]): Annotated features.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    features: list[PlasmidFeature] = Field(
        default_factory=list, title="Features", description="Features annotated on this sequence"
    )

    @property
    def feature_names(self) -> list[str]:
        """Names of the annotated features."""
        return [f.name for f in self.features]


# Input:
class PlannotateAnnotateInput(BaseToolInput):
    """Input for pLannotate.

    Attributes:
        sequences (list[str]): DNA sequences (plasmids or other engineered DNA), labeled
            positionally (``seq_0``, ``seq_1``, ...). IUPAC ambiguity codes are accepted.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA sequences to annotate")

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_sequences(cls, value: Any) -> Any:
        """Wrap a single sequence in a list, uppercase, and check the DNA alphabet."""
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list):
            return value
        cleaned = []
        for i, raw in enumerate(value):
            if not isinstance(raw, str):
                return value
            seq = "".join(raw.split()).upper()
            if not seq:
                raise ValueError(f"sequence {i} is empty")
            bad = set(seq) - _DNA_ALPHABET
            if bad:
                raise ValueError(f"sequence {i} has non-DNA characters: {''.join(sorted(bad))}")
            cleaned.append(seq)
        return cleaned


# Output:
class PlannotateAnnotateOutput(BaseToolOutput):
    """Output of pLannotate.

    Attributes:
        results (list[PlannotateSequenceResult]): One entry per input sequence, in input order.
    """

    results: list[PlannotateSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence features, in input order"
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")
        columns = ["sequence_id", *PlasmidFeature.model_fields]
        rows = [{"sequence_id": r.sequence_id, **f.model_dump()} for r in self.results for f in r.features]
        df = pd.DataFrame(rows, columns=columns)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class PlannotateAnnotateConfig(BaseConfig):
    """Configuration for pLannotate.

    Attributes:
        linear (bool): Treat sequences as linear DNA (``--linear``); default circular,
            which also finds features spanning the origin.
        detailed (bool): Use pLannotate's more-detailed search, which reports more
            features and more false positives (``--detailed``).
        fast (bool): Search only the SnapGene and FPbase databases, skipping Swiss-Prot
            and Rfam (``--fast``).
        num_threads (int): Annotation sources searched in parallel (``--cores``). Default 1.
    """

    linear: bool = ConfigField(title="Linear", default=False, description="Treat sequences as linear DNA, not circular")
    detailed: bool = ConfigField(
        title="Detailed", default=False, description="More-detailed search: more features and more false positives"
    )
    fast: bool = ConfigField(
        title="Fast", default=False, description="Search only SnapGene and FPbase, skipping Swiss-Prot and Rfam"
    )
    num_threads: int = ConfigField(
        title="Parallel Sources",
        default=1,
        ge=1,
        include_in_key=False,
        description="Annotation sources searched in parallel (--cores)",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def _read_fasta_sequence(path: Path) -> str:
    return "".join(line.strip() for line in path.read_text().splitlines() if not line.startswith(">"))


def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return PlannotateAnnotateInput(sequences=[_read_fasta_sequence(_EXAMPLE_PLASMID)])


@tool(
    key="plannotate-annotate",
    label="pLannotate Plasmid Annotation",
    category="gene_annotation",
    input_class=PlannotateAnnotateInput,
    config_class=PlannotateAnnotateConfig,
    output_class=PlannotateAnnotateOutput,
    description="Annotate features (promoters, CDS, origins, markers, ncRNA) on engineered plasmids with pLannotate",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=32,
    cacheable=True,
)
def run_plannotate_annotate(
    inputs: PlannotateAnnotateInput, config: PlannotateAnnotateConfig, instance: Any = None
) -> PlannotateAnnotateOutput:
    """Annotate engineered DNA against pLannotate's feature databases.

    pLannotate searches SnapGene's common-feature set (BLAST), FPbase fluorescent
    proteins and Swiss-Prot (DIAMOND) and Rfam (Infernal), then resolves
    overlapping hits into one feature map per sequence. Sequences in a call are
    searched together, which pLannotate guarantees gives the same features as
    annotating each one alone.

    Args:
        inputs (PlannotateAnnotateInput): DNA sequences.
        config (PlannotateAnnotateConfig): Topology and search-mode settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        PlannotateAnnotateOutput: One result per input sequence with its features.

    Examples:
        >>> result = run_plannotate_annotate(PlannotateAnnotateInput(sequences=[puc19]), PlannotateAnnotateConfig())
        >>> "AmpR" in result.results[0].feature_names
        True
    """
    logger.debug("Running pLannotate on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "plannotate",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "linear": config.linear,
            "detailed": config.detailed,
            "fast": config.fast,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    results = [
        PlannotateSequenceResult(sequence_id=r["sequence_id"], features=[PlasmidFeature(**f) for f in r["features"]])
        for r in output_data["results"]
    ]
    return PlannotateAnnotateOutput(
        metadata={
            "linear": config.linear,
            "detailed": config.detailed,
            "fast": config.fast,
            "plannotate_version": output_data.get("plannotate_version"),
            "database_version": output_data.get("database_version"),
        },
        results=results,
    )
