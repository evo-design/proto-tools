"""Detect anti-phage defense systems in nucleotide sequences with DefenseFinder."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

_DNA_ALPHABET = frozenset("ACGTN")


# ============================================================================
# Data Models
# ============================================================================
class DefenseGene(BaseModel):
    """One protein assigned to a detected defense system.

    Attributes:
        protein_id (str): Predicted protein ID (``<sequence_id>_<n>``, the n-th gene pyrodigal called).
        gene_name (str): Name of the model component (HMM profile) the protein matched.
        sys_id (str): ID of the system the protein belongs to.
        position (int): 1-indexed rank of the protein along the sequence.
        start (int): CDS start on the input sequence, 1-indexed.
        end (int): CDS end on the input sequence, 1-indexed inclusive.
        strand (Literal['+', '-']): CDS strand.
        i_evalue (float): Independent E-value of the profile hit.
        score (float): Bit score of the profile hit.
        profile_coverage (float): Fraction of the profile covered by the hit.
        sequence_coverage (float): Fraction of the protein covered by the hit.
        hit_status (str): MacSyFinder status of the gene in the system (``mandatory``, ``accessory``, ...).
    """

    protein_id: str = Field(title="Protein ID", description="Predicted protein ID, <sequence_id>_<gene number>")
    gene_name: str = Field(title="Gene Name", description="Model component (HMM profile) the protein matched")
    sys_id: str = Field(title="System ID", description="ID of the system this protein belongs to")
    position: int = Field(title="Position", description="1-indexed rank of the protein along the sequence")
    start: int = Field(title="Start", description="CDS start on the input sequence, 1-indexed")
    end: int = Field(title="End", description="CDS end on the input sequence, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="CDS strand")
    i_evalue: float = Field(title="i-Evalue", description="Independent E-value of the profile hit")
    score: float = Field(title="Score", description="Bit score of the profile hit")
    profile_coverage: float = Field(title="Profile Coverage", description="Fraction of the profile covered by the hit")
    sequence_coverage: float = Field(
        title="Sequence Coverage", description="Fraction of the protein covered by the hit"
    )
    hit_status: str = Field(
        title="Hit Status", description="MacSyFinder role in the system, e.g. mandatory or accessory"
    )


class DefenseSystem(BaseModel):
    """One defense (or anti-defense) system DefenseFinder found.

    Attributes:
        sys_id (str): System ID.
        type (str): System type, e.g. ``RM`` or ``Cas``.
        subtype (str): System subtype, e.g. ``RM_Type_I`` or ``CAS_Class1-Subtype-I-E``.
        activity (str): ``Defense`` or ``Antidefense``.
        genes (list[DefenseGene]): The system's proteins in sequence order.
    """

    sys_id: str = Field(title="System ID", description="DefenseFinder system ID")
    type: str = Field(title="Type", description="System type, e.g. RM, Cas, Gabija")
    subtype: str = Field(title="Subtype", description="System subtype, e.g. CAS_Class1-Subtype-I-E")
    activity: str = Field(title="Activity", description="Defense or Antidefense")
    genes: list[DefenseGene] = Field(default_factory=list, title="Genes", description="System proteins in order")

    @property
    def start(self) -> int:
        """Leftmost CDS coordinate of the system, 1-indexed."""
        return min(min(g.start, g.end) for g in self.genes)

    @property
    def end(self) -> int:
        """Rightmost CDS coordinate of the system, 1-indexed inclusive."""
        return max(max(g.start, g.end) for g in self.genes)


class DefenseFinderSequenceResult(BaseModel):
    """DefenseFinder results for one input sequence.

    Attributes:
        sequence_id (str): ID of the input sequence.
        num_proteins (int): Proteins pyrodigal predicted on the sequence.
        systems (list[DefenseSystem]): Systems detected, in sequence order.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    num_proteins: int = Field(title="Proteins", description="Number of proteins pyrodigal predicted")
    systems: list[DefenseSystem] = Field(default_factory=list, title="Systems", description="Detected systems")

    @property
    def subtypes(self) -> list[str]:
        """Subtypes of the detected systems, in sequence order."""
        return [s.subtype for s in self.systems]


# Input:
class DefenseFinderSystemsInput(BaseToolInput):
    """Input for DefenseFinder system detection.

    Attributes:
        sequences (list[str]): DNA sequences (loci, contigs or genomes), each searched as its own
            replicon. Labeled ``seq_0``, ``seq_1``, ... in input order.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA sequences, each searched as one replicon")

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
            bad = set(seq) - _DNA_ALPHABET
            if not seq:
                raise ValueError(f"sequence {i} is empty")
            if bad:
                raise ValueError(f"sequence {i} has non-DNA characters: {''.join(sorted(bad))}")
            cleaned.append(seq)
        return cleaned


# Output:
class DefenseFinderSystemsOutput(BaseToolOutput):
    """Output of DefenseFinder system detection.

    Attributes:
        results (list[DefenseFinderSequenceResult]): One entry per input sequence, in input order.
    """

    results: list[DefenseFinderSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence detected systems, in input order"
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
        rows = [
            {
                "sequence_id": result.sequence_id,
                "sys_id": system.sys_id,
                "type": system.type,
                "subtype": system.subtype,
                "activity": system.activity,
                **gene.model_dump(exclude={"sys_id"}),
            }
            for result in self.results
            for system in result.systems
            for gene in system.genes
        ]
        df = pd.DataFrame(rows)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class DefenseFinderSystemsConfig(BaseConfig):
    """Configuration for DefenseFinder system detection.

    Attributes:
        coverage (float): Minimal profile coverage for a hit (``--coverage``). Default 0.4.
        use_gathering_cutoffs (bool): Filter hits with each profile's GA cutoff; False runs
            ``--no-cut-ga``. Default True.
        antidefense (Literal['off', 'also', 'only']): Also, or only, search AntiDefenseFinder models
            (``-a`` / ``-A``). Default ``off``.
        num_threads (int): Workers (``--workers``); 0 uses every CPU the process may run on.
    """

    coverage: float = ConfigField(
        title="Profile Coverage", default=0.4, gt=0, le=1, description="Minimal fraction of each profile a hit covers"
    )
    use_gathering_cutoffs: bool = ConfigField(
        title="Gathering Cutoffs",
        default=True,
        description="Filter hits by each profile's GA cutoff (False: --no-cut-ga)",
    )
    antidefense: Literal["off", "also", "only"] = ConfigField(
        title="Anti-defense Models", default="off", description="Also, or only, search AntiDefenseFinder models"
    )
    num_threads: int = ConfigField(
        title="Threads", default=0, ge=0, include_in_key=False, description="Workers; 0 uses every CPU available"
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """E. coli K-12 MG1655 CRISPR-Cas I-E and type I restriction-modification loci."""
    fasta = Path(__file__).parent / "examples" / "ecoli_k12_defense_loci.fasta"
    sequences: list[str] = []
    current: list[str] = []
    for line in fasta.read_text().splitlines():
        if line.startswith(">"):
            if current:
                sequences.append("".join(current))
            current = []
        else:
            current.append(line.strip())
    sequences.append("".join(current))
    return DefenseFinderSystemsInput(sequences=sequences)


@tool(
    key="defensefinder-systems",
    label="DefenseFinder Systems",
    category="gene_annotation",
    input_class=DefenseFinderSystemsInput,
    config_class=DefenseFinderSystemsConfig,
    output_class=DefenseFinderSystemsOutput,
    description="Detect anti-phage defense systems (and Cas systems) in DNA sequences with DefenseFinder",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=16,
    cacheable=True,
)
def run_defensefinder_systems(
    inputs: DefenseFinderSystemsInput, config: DefenseFinderSystemsConfig, instance: Any = None
) -> DefenseFinderSystemsOutput:
    """Detect defense systems in each DNA sequence with DefenseFinder 3.0 and models 3.1.0.

    Each sequence runs as its own replicon: pyrodigal predicts its proteins
    (meta mode below 100 kb, as DefenseFinder does), MacSyFinder searches them
    with the DefenseFinder and CasFinder profiles, and the system rules decide
    which gene sets form a complete system.

    Args:
        inputs (DefenseFinderSystemsInput): DNA sequences.
        config (DefenseFinderSystemsConfig): Coverage, cutoff and model-set settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        DefenseFinderSystemsOutput: Per-sequence detected systems with their genes.

    Examples:
        >>> result = run_defensefinder_systems(example_input(), DefenseFinderSystemsConfig())
        >>> result.results[0].subtypes
        ['CAS_Class1-Subtype-I-E']
    """
    logger.debug("Running DefenseFinder on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "defensefinder",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "coverage": config.coverage,
            "use_gathering_cutoffs": config.use_gathering_cutoffs,
            "antidefense": config.antidefense,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    results = [DefenseFinderSequenceResult(**r) for r in output_data["results"]]
    return DefenseFinderSystemsOutput(
        metadata={
            "defensefinder_version": output_data.get("defensefinder_version"),
            "models": output_data.get("models"),
            "coverage": config.coverage,
            "use_gathering_cutoffs": config.use_gathering_cutoffs,
            "antidefense": config.antidefense,
        },
        results=results,
    )
