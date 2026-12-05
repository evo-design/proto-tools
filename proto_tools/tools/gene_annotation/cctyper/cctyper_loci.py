"""Detect and subtype CRISPR-Cas loci (Cas operons and CRISPR arrays) with CRISPRCasTyper."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

_DNA_ALPHABET = frozenset("ACGTN")
# pyrodigal refuses to train single-genome mode on shorter sequences.
_SINGLE_MODE_MIN_LENGTH = 20_000


# ============================================================================
# Data Models
# ============================================================================
class CCTyperCasGene(BaseModel):
    """One Cas HMM hit assigned to an operon.

    Attributes:
        hmm (str): Name of the Cas HMM profile the protein matched, e.g. ``Cas1_0_IE``.
        gene_number (int): 1-indexed rank of the protein among the genes pyrodigal called on the sequence.
        start (int): CDS start on the input sequence, 1-indexed.
        end (int): CDS end on the input sequence, 1-indexed inclusive.
        strand (Literal['+', '-']): CDS strand.
        evalue (float): E-value of the HMM hit (as CRISPRCasTyper reports it, three significant digits).
        sequence_coverage (float): Fraction of the protein covered by the hit.
        hmm_coverage (float): Fraction of the HMM covered by the hit.
    """

    hmm: str = Field(title="HMM", description="Cas HMM profile the protein matched")
    gene_number: int = Field(title="Gene Number", description="1-indexed rank of the protein along the sequence")
    start: int = Field(title="Start", description="CDS start on the input sequence, 1-indexed")
    end: int = Field(title="End", description="CDS end on the input sequence, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="CDS strand")
    evalue: float = Field(title="E-value", description="E-value of the HMM hit")
    sequence_coverage: float = Field(title="Sequence Coverage", description="Fraction of the protein covered")
    hmm_coverage: float = Field(title="HMM Coverage", description="Fraction of the HMM covered")


class CCTyperCasOperon(BaseModel):
    """One Cas operon and its subtype prediction.

    Attributes:
        operon_id (str): Operon ID, ``<sequence_id>@<n>``.
        start (int): Operon start, 1-indexed.
        end (int): Operon end, 1-indexed inclusive.
        prediction (str): Subtype call, e.g. ``I-E``, ``Hybrid(I-E,I-F)``, ``Ambiguous`` or ``False``.
        best_types (list[str]): Highest-scoring subtype(s); several for hybrid and ambiguous operons.
        best_score (float): Score of the highest-scoring subtype.
        complete_interference (list[str]): Interference-module completeness per best type, e.g. ``100%`` or ``NA``.
        complete_adaptation (list[str]): Adaptation-module completeness per best type.
        strand_interference (int | None): 1 or -1 when the interference genes share a strand, 0 if mixed,
            None if there are none.
        strand_adaptation (int | None): The same for the adaptation genes.
        putative (bool): True for operons CRISPRCasTyper lists as putative (``False`` or ``Ambiguous`` calls).
        genes (list[CCTyperCasGene]): Cas genes in the operon, in sequence order.
    """

    operon_id: str = Field(title="Operon ID", description="Operon ID, <sequence_id>@<n>")
    start: int = Field(title="Start", description="Operon start, 1-indexed")
    end: int = Field(title="End", description="Operon end, 1-indexed inclusive")
    prediction: str = Field(title="Prediction", description="Subtype call, e.g. I-E, Hybrid(...), Ambiguous, False")
    best_types: list[str] = Field(title="Best Types", description="Highest-scoring subtype(s)")
    best_score: float = Field(title="Best Score", description="Score of the highest-scoring subtype")
    complete_interference: list[str] = Field(
        title="Interference Completeness", description="Interference-module completeness per best type"
    )
    complete_adaptation: list[str] = Field(
        title="Adaptation Completeness", description="Adaptation-module completeness per best type"
    )
    strand_interference: int | None = Field(
        title="Interference Strand", description="Interference genes' strand: 1, -1, 0 if mixed, None if none"
    )
    strand_adaptation: int | None = Field(
        title="Adaptation Strand", description="Adaptation genes' strand: 1, -1, 0 if mixed, None if none"
    )
    putative: bool = Field(title="Putative", description="Listed as putative (False or Ambiguous call)")
    genes: list[CCTyperCasGene] = Field(default_factory=list, title="Genes", description="Cas genes in sequence order")


class CCTyperCrisprArray(BaseModel):
    """One CRISPR array and its repeat-based subtype prediction.

    Attributes:
        crispr_id (str): Array ID.
        start (int): Array start, 1-indexed.
        end (int): Array end, 1-indexed inclusive.
        consensus_repeat (str): Consensus direct repeat.
        num_repeats (int): Number of repeats.
        repeat_length (float): Mean repeat length (nt); fractional for arrays found by repeat matching.
        spacer_length_mean (float): Mean spacer length (nt).
        repeat_identity (float): Mean identity between repeats (%).
        spacer_identity (float): Mean identity between spacers (%).
        spacer_length_sem (float): Standard error of the mean spacer length.
        trusted (bool): Whether CRISPRCasTyper trusts the array (repeat/spacer identity, length SEM,
            subtype probability, adjacency to a Cas operon).
        prediction (str): Subtype associated with the repeat, or ``Unknown`` below the probability cut-off.
        subtype (str): Most probable repeat subtype.
        subtype_probability (float): Probability of ``subtype``.
        spacers (list[str]): Spacer sequences in array order.
    """

    crispr_id: str = Field(title="CRISPR ID", description="CRISPR array ID")
    start: int = Field(title="Start", description="Array start, 1-indexed")
    end: int = Field(title="End", description="Array end, 1-indexed inclusive")
    consensus_repeat: str = Field(title="Consensus Repeat", description="Consensus direct repeat")
    num_repeats: int = Field(title="Repeats", description="Number of repeats")
    repeat_length: float = Field(title="Repeat Length", description="Mean repeat length (nt)")
    spacer_length_mean: float = Field(title="Mean Spacer Length", description="Mean spacer length (nt)")
    repeat_identity: float = Field(title="Repeat Identity", description="Mean identity between repeats (%)")
    spacer_identity: float = Field(title="Spacer Identity", description="Mean identity between spacers (%)")
    spacer_length_sem: float = Field(title="Spacer Length SEM", description="Standard error of mean spacer length")
    trusted: bool = Field(title="Trusted", description="Whether CRISPRCasTyper trusts the array")
    prediction: str = Field(title="Prediction", description="Repeat-based subtype, or Unknown below the cut-off")
    subtype: str = Field(title="Subtype", description="Most probable repeat subtype")
    subtype_probability: float = Field(title="Subtype Probability", description="Probability of the subtype")
    spacers: list[str] = Field(default_factory=list, title="Spacers", description="Spacer sequences in array order")


class CCTyperLocus(BaseModel):
    """A Cas operon joined to its nearby CRISPR arrays, with the consensus subtype.

    Attributes:
        operon_id (str): ID of the Cas operon.
        start (int): Operon start, 1-indexed.
        end (int): Operon end, 1-indexed inclusive.
        prediction (str): Consensus subtype from the operon and the arrays' repeats.
        crispr_ids (list[str]): IDs of the arrays joined to the operon.
        distances (list[int]): Distance (bp) from the operon to each array.
        prediction_cas (str): Subtype call of the operon alone.
        prediction_crisprs (list[str]): Repeat-based subtype of each array.
        putative (bool): True for loci CRISPRCasTyper lists as putative (``Unknown`` or ``Putative`` calls).
    """

    operon_id: str = Field(title="Operon ID", description="ID of the Cas operon")
    start: int = Field(title="Start", description="Operon start, 1-indexed")
    end: int = Field(title="End", description="Operon end, 1-indexed inclusive")
    prediction: str = Field(title="Prediction", description="Consensus subtype from operon and repeats")
    crispr_ids: list[str] = Field(title="CRISPR IDs", description="Arrays joined to the operon")
    distances: list[int] = Field(title="Distances", description="Distance (bp) from the operon to each array")
    prediction_cas: str = Field(title="Cas Prediction", description="Subtype call of the operon alone")
    prediction_crisprs: list[str] = Field(title="CRISPR Predictions", description="Repeat subtype of each array")
    putative: bool = Field(title="Putative", description="Listed as putative (Unknown or Putative call)")


class CCTyperSequenceResult(BaseModel):
    """CRISPRCasTyper results for one input sequence.

    Attributes:
        sequence_id (str): ID of the input sequence.
        num_genes (int): Genes pyrodigal predicted on the sequence.
        loci (list[CCTyperLocus]): CRISPR-Cas loci (operon plus arrays), certain then putative.
        cas_operons (list[CCTyperCasOperon]): Cas operons, with or without arrays, certain then putative.
        crispr_arrays (list[CCTyperCrisprArray]): Every CRISPR array found, trusted or not.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    num_genes: int = Field(title="Genes", description="Number of genes pyrodigal predicted")
    loci: list[CCTyperLocus] = Field(default_factory=list, title="Loci", description="CRISPR-Cas loci")
    cas_operons: list[CCTyperCasOperon] = Field(default_factory=list, title="Cas Operons", description="Cas operons")
    crispr_arrays: list[CCTyperCrisprArray] = Field(
        default_factory=list, title="CRISPR Arrays", description="All CRISPR arrays, trusted or not"
    )

    @property
    def subtypes(self) -> list[str]:
        """Subtype calls of the certain (non-putative) Cas operons, in sequence order."""
        return [operon.prediction for operon in self.cas_operons if not operon.putative]


# Input:
class CCTyperLociInput(BaseToolInput):
    """Input for CRISPRCasTyper locus detection.

    Attributes:
        sequences (list[str]): DNA sequences (loci, contigs or genomes), each searched on its own.
            Labeled ``seq_0``, ``seq_1``, ... in input order.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA sequences, each searched on its own")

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
class CCTyperLociOutput(BaseToolOutput):
    """Output of CRISPRCasTyper locus detection.

    Attributes:
        results (list[CCTyperSequenceResult]): One entry per input sequence, in input order.
    """

    results: list[CCTyperSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence loci, operons and arrays, in input order"
    )

    @property
    def output_format_options(self) -> list[str]:
        """Return the supported output format options."""
        return ["json", "csv"]

    @property
    def output_format_default(self) -> str:
        """Return the default output format."""
        return "json"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Export the full nested result as JSON, or one CSV row per Cas operon and CRISPR array."""
        import json

        import pandas as pd

        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(json.dumps(self.model_dump(mode="json"), indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Unsupported format: {file_format}")
        operon_rows = [
            {
                "sequence_id": result.sequence_id,
                "feature": "cas_operon",
                "id": operon.operon_id,
                "start": operon.start,
                "end": operon.end,
                "prediction": operon.prediction,
                "putative": operon.putative,
                "genes": ";".join(g.hmm for g in operon.genes),
            }
            for result in self.results
            for operon in result.cas_operons
        ]
        array_rows = [
            {
                "sequence_id": result.sequence_id,
                "feature": "crispr_array",
                "id": array.crispr_id,
                "start": array.start,
                "end": array.end,
                "prediction": array.prediction,
                "putative": not array.trusted,
                "consensus_repeat": array.consensus_repeat,
                "num_repeats": array.num_repeats,
            }
            for result in self.results
            for array in result.crispr_arrays
        ]
        pd.DataFrame(operon_rows + array_rows).to_csv(path, index=False)


# Config:
class CCTyperLociConfig(BaseConfig):
    """Configuration for CRISPRCasTyper locus detection.

    Attributes:
        prodigal_mode (Literal['meta', 'single']): pyrodigal gene-calling mode (``--prodigal``). Default
            ``meta``, unlike upstream's ``single``, because single mode needs sequences of at least 20 kb.
        circular (bool): Treat each sequence as circular (``--circular``). Default False.
        max_gap_genes (int): Most unknown genes allowed between Cas genes in an operon (``--dist``). Default 3.
        evalue (float): HMM E-value threshold (``--overall_eval``). Default 0.01.
        min_sequence_coverage (float): Minimal protein coverage of an HMM hit (``--overall_cov_seq``). Default 0.3.
        min_hmm_coverage (float): Minimal HMM coverage of a hit (``--overall_cov_hmm``). Default 0.3.
        crispr_cas_distance (int): Max distance (bp) joining a Cas operon and a CRISPR array (``--ccd``).
            Default 10000.
        repeat_probability (float): Probability cut-off for a repeat's subtype call (``--pred_prob``).
            Default 0.75.
        min_repeats (int): Minimal repeats in a CRISPR array (``--minNR``). Default 3.
        num_threads (int): Threads (``--threads``); 0 uses every CPU the process may run on.
    """

    prodigal_mode: Literal["meta", "single"] = ConfigField(
        title="Prodigal Mode", default="meta", description="Gene calling mode; single needs sequences of >= 20 kb"
    )
    circular: bool = ConfigField(title="Circular", default=False, description="Treat each sequence as circular")
    max_gap_genes: int = ConfigField(
        title="Max Gap Genes", default=3, ge=0, description="Most unknown genes allowed between Cas genes"
    )
    evalue: float = ConfigField(title="E-value", default=0.01, gt=0, description="HMM hit E-value threshold")
    min_sequence_coverage: float = ConfigField(
        title="Min Sequence Coverage", default=0.3, ge=0, le=1, description="Minimal protein coverage of a hit"
    )
    min_hmm_coverage: float = ConfigField(
        title="Min HMM Coverage", default=0.3, ge=0, le=1, description="Minimal HMM coverage of a hit"
    )
    crispr_cas_distance: int = ConfigField(
        title="CRISPR-Cas Distance", default=10000, ge=0, description="Max bp joining a Cas operon and an array"
    )
    repeat_probability: float = ConfigField(
        title="Repeat Probability", default=0.75, ge=0, le=1, description="Cut-off for a repeat's subtype call"
    )
    min_repeats: int = ConfigField(title="Min Repeats", default=3, ge=2, description="Minimal repeats in an array")
    num_threads: int = ConfigField(
        title="Threads", default=0, ge=0, include_in_key=False, description="Threads; 0 uses every CPU available"
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """E. coli K-12 MG1655 CRISPR-Cas I-E and type I restriction-modification loci."""
    fasta = Path(__file__).parent / "examples" / "ecoli_k12_loci.fasta"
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
    return CCTyperLociInput(sequences=sequences)


@tool(
    key="cctyper-loci",
    label="CRISPRCasTyper Loci",
    category="gene_annotation",
    input_class=CCTyperLociInput,
    config_class=CCTyperLociConfig,
    output_class=CCTyperLociOutput,
    description="Detect and subtype CRISPR-Cas loci (Cas operons and CRISPR arrays) with CRISPRCasTyper",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=16,
    cacheable=True,
)
def run_cctyper_loci(inputs: CCTyperLociInput, config: CCTyperLociConfig, instance: Any = None) -> CCTyperLociOutput:
    """Find Cas operons and CRISPR arrays in each DNA sequence and predict their subtypes with CRISPRCasTyper 1.9.0.

    Each sequence runs on its own: pyrodigal-gv calls genes, pyhmmer searches them
    with the Cas HMMs, the operons are typed by the subtype scoring scheme, diced
    finds CRISPR arrays, an XGBoost model types each consensus repeat, and arrays
    within ``crispr_cas_distance`` of an operon join it in a CRISPR-Cas locus.

    Args:
        inputs (CCTyperLociInput): DNA sequences.
        config (CCTyperLociConfig): Gene calling, threshold and joining settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        CCTyperLociOutput: Per-sequence CRISPR-Cas loci, Cas operons and CRISPR arrays.

    Examples:
        >>> result = run_cctyper_loci(example_input(), CCTyperLociConfig())
        >>> result.results[0].loci[0].prediction
        'I-E'
    """
    if config.prodigal_mode == "single":
        short = [i for i, seq in enumerate(inputs.sequences) if len(seq) < _SINGLE_MODE_MIN_LENGTH]
        if short:
            raise ValueError(f"prodigal_mode='single' needs sequences of >= 20,000 nt; sequences {short} are shorter")
    logger.debug("Running CRISPRCasTyper on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "cctyper",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "prodigal_mode": config.prodigal_mode,
            "circular": config.circular,
            "max_gap_genes": config.max_gap_genes,
            "evalue": config.evalue,
            "min_sequence_coverage": config.min_sequence_coverage,
            "min_hmm_coverage": config.min_hmm_coverage,
            "crispr_cas_distance": config.crispr_cas_distance,
            "repeat_probability": config.repeat_probability,
            "min_repeats": config.min_repeats,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    results = [CCTyperSequenceResult(**r) for r in output_data["results"]]
    return CCTyperLociOutput(
        metadata={
            "cctyper_version": output_data.get("cctyper_version"),
            "repeat_search_backend": output_data.get("repeat_search_backend"),
            "prodigal_mode": config.prodigal_mode,
        },
        results=results,
    )
