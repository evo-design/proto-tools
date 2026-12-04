"""Predict tRNA genes, their isotypes and anticodons in nucleotide sequences with tRNAscan-SE."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

_NUCLEOTIDE_ALPHABET = frozenset("ACGTURYSWKMBDHVN")

# Example: Escherichia coli tRNA-Phe (pheV).
_ECOLI_TRNA_PHE = "GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"


# ============================================================================
# Data Models
# ============================================================================
class TrnaPrediction(BaseModel):
    """One tRNA gene predicted by tRNAscan-SE.

    Attributes:
        trna_number (int): Index of this tRNA on its sequence (1, 2, ...), as tRNAscan-SE numbers it.
        start (int): First base of the tRNA, 1-indexed. Greater than ``end`` on the minus strand.
        end (int): Last base of the tRNA, 1-indexed, inclusive.
        strand (Literal['+', '-']): Strand of the gene.
        isotype (str): Isotype called from the anticodon (``Phe``, ``SeC``, ``Sup``, ``Undet``, ...).
        anticodon (str): Anticodon read 5' to 3' (``NNN`` when undetermined).
        anticodon_start (int | None): Anticodon start on the input sequence, 1-indexed.
        anticodon_end (int | None): Anticodon end on the input sequence, 1-indexed, inclusive.
        intron_start (int | None): Intron start on the input sequence, None without an intron.
        intron_end (int | None): Intron end on the input sequence, None without an intron.
        score (float): Infernal bit score of the general tRNA model.
        isotype_model (str | None): Best-scoring isotype-specific model; None in general, mito and organellar modes.
        isotype_model_score (float | None): Bit score of ``isotype_model``.
        isotype_scores (dict[str, float]): Bit score of every isotype-specific model.
        note (str | None): tRNAscan-SE note, e.g. ``pseudo`` for a predicted pseudogene.
        sequence (str): Predicted mature tRNA sequence (intron in lowercase).
        secondary_structure (str): Predicted cloverleaf in bracket notation (``>``/``<`` pairs).
    """

    trna_number: int = Field(title="tRNA Number", description="Index of the tRNA on its sequence, from 1")
    start: int = Field(title="Start", description="First base, 1-indexed; greater than end on the minus strand")
    end: int = Field(title="End", description="Last base, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="Strand of the tRNA gene")
    isotype: str = Field(title="Isotype", description="Isotype from the anticodon, e.g. Phe, SeC, Sup, Undet")
    anticodon: str = Field(title="Anticodon", description="Anticodon, 5' to 3'")
    anticodon_start: int | None = Field(
        default=None, title="Anticodon Start", description="Anticodon start on the sequence, 1-indexed"
    )
    anticodon_end: int | None = Field(
        default=None, title="Anticodon End", description="Anticodon end on the sequence, 1-indexed inclusive"
    )
    intron_start: int | None = Field(default=None, title="Intron Start", description="Intron start, None if none")
    intron_end: int | None = Field(default=None, title="Intron End", description="Intron end, None if none")
    score: float = Field(title="Score", description="Bit score of the general tRNA covariance model")
    isotype_model: str | None = Field(
        default=None, title="Isotype Model", description="Best-scoring isotype-specific model"
    )
    isotype_model_score: float | None = Field(
        default=None, title="Isotype Model Score", description="Bit score of the best isotype-specific model"
    )
    isotype_scores: dict[str, float] = Field(
        default_factory=dict, title="Isotype Scores", description="Bit score of each isotype-specific model"
    )
    note: str | None = Field(default=None, title="Note", description="tRNAscan-SE note, e.g. pseudo")
    sequence: str = Field(default="", title="Sequence", description="Predicted tRNA sequence, intron lowercase")
    secondary_structure: str = Field(
        default="", title="Secondary Structure", description="Predicted cloverleaf, > and < mark paired bases"
    )

    @property
    def is_pseudogene(self) -> bool:
        """Whether tRNAscan-SE flagged the prediction as a likely pseudogene."""
        return bool(self.note) and "pseudo" in str(self.note)


class TrnascanSESequenceResult(BaseModel):
    """tRNA predictions for one input sequence.

    Attributes:
        sequence_id (str): ID of the input sequence.
        trnas (list[TrnaPrediction]): Predicted tRNAs, in tRNAscan-SE order.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    trnas: list[TrnaPrediction] = Field(
        default_factory=list, title="tRNAs", description="Predicted tRNA genes on this sequence"
    )

    @property
    def num_trnas(self) -> int:
        """Number of predicted tRNAs."""
        return len(self.trnas)


# Input:
class TrnascanSEScanInput(BaseToolInput):
    """Input for tRNAscan-SE.

    Attributes:
        sequences (list[str]): DNA or RNA sequences, labeled positionally
            (``seq_0``, ``seq_1``, ...). IUPAC codes are accepted; ``U`` is written as ``T``.
    """

    sequences: list[str] = InputField(title="Sequences", description="DNA or RNA sequences to scan for tRNA genes")

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_sequences(cls, value: Any) -> Any:
        """Wrap a single sequence, uppercase, write U as T, and check the alphabet."""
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
            bad = set(seq) - _NUCLEOTIDE_ALPHABET
            if bad:
                raise ValueError(f"sequence {i} has non-nucleotide characters: {''.join(sorted(bad))}")
            cleaned.append(seq.replace("U", "T"))
        return cleaned


# Output:
class TrnascanSEScanOutput(BaseToolOutput):
    """Output of tRNAscan-SE.

    Attributes:
        results (list[TrnascanSESequenceResult]): One entry per input sequence, in input order.
    """

    results: list[TrnascanSESequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence tRNA predictions, in input order"
    )

    @property
    def num_trnas(self) -> int:
        """Total number of predicted tRNAs."""
        return sum(r.num_trnas for r in self.results)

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
        columns = ["sequence_id", *TrnaPrediction.model_fields]
        rows = [
            {"sequence_id": result.sequence_id, **trna.model_dump()} for result in self.results for trna in result.trnas
        ]
        df = pd.DataFrame(rows, columns=columns)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class TrnascanSEScanConfig(BaseConfig):
    """Configuration for tRNAscan-SE.

    Attributes:
        search_mode (Literal['eukaryotic', 'bacterial', 'archaeal', 'general', 'mito_mammal',
            'mito_vert', 'organellar']): Model set to search with (``-E``, ``-B``, ``-A``, ``-G``,
            ``-M mammal``, ``-M vert``, ``-O``). Default ``eukaryotic``, as upstream.
        score_threshold (float): Report tRNAs scoring at least this many bits (``-X``). Default 20.
        pseudogene_check (bool): Flag likely pseudogenes in ``note``; False passes ``-D``. Default True.
        max_sensitivity (bool): Run Infernal without the HMM filter (``--max``); much slower.
        num_threads (int): Infernal threads (``--thread``); 0 uses every CPU the process may run on.
    """

    search_mode: Literal["eukaryotic", "bacterial", "archaeal", "general", "mito_mammal", "mito_vert", "organellar"] = (
        ConfigField(
            title="Search Mode",
            default="eukaryotic",
            description="Model set: eukaryotic, bacterial, archaeal, general, mito_mammal, mito_vert, organellar",
        )
    )
    score_threshold: float = ConfigField(
        title="Score Threshold", default=20.0, description="Minimum tRNA bit score to report (-X)"
    )
    pseudogene_check: bool = ConfigField(
        title="Pseudogene Check", default=True, description="Flag likely pseudogenes; False skips the check (-D)"
    )
    max_sensitivity: bool = ConfigField(
        title="Maximum Sensitivity", default=False, description="Search without the HMM filter (--max); very slow"
    )
    num_threads: int = ConfigField(
        title="Threads",
        default=0,
        ge=0,
        include_in_key=False,
        description="Infernal threads; 0 uses every CPU available to the process",
    )


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples."""
    return TrnascanSEScanInput(sequences=[_ECOLI_TRNA_PHE])


@tool(
    key="trnascan-se-scan",
    label="tRNAscan-SE",
    category="gene_annotation",
    input_class=TrnascanSEScanInput,
    config_class=TrnascanSEScanConfig,
    output_class=TrnascanSEScanOutput,
    description="Predict tRNA genes, isotypes, anticodons and cloverleaf structures with tRNAscan-SE 2.0",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=64,
    cacheable=True,
)
def run_trnascan_se_scan(
    inputs: TrnascanSEScanInput, config: TrnascanSEScanConfig, instance: Any = None
) -> TrnascanSEScanOutput:
    """Predict tRNA genes in each input sequence.

    tRNAscan-SE 2.0 finds tRNA candidates with Infernal and a general tRNA
    covariance model, assigns the isotype from the anticodon, rescores each
    candidate against every isotype-specific model, and flags pseudogenes.

    Args:
        inputs (TrnascanSEScanInput): DNA or RNA sequences.
        config (TrnascanSEScanConfig): Search mode and thresholds.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        TrnascanSEScanOutput: One result per input sequence with its predicted tRNAs.

    Examples:
        >>> result = run_trnascan_se_scan(
        ...     TrnascanSEScanInput(
        ...         sequences=["GCCCGGATAGCTCAGTCGGTAGAGCAGGGGATTGAAAATCCCCGTGTCCTTGGTTCGATTCCGAGTCCGGGCACCA"]
        ...     ),
        ...     TrnascanSEScanConfig(search_mode="bacterial"),
        ... )
        >>> trna = result.results[0].trnas[0]
        >>> trna.isotype, trna.anticodon
        ('Phe', 'GAA')
    """
    logger.debug("Running tRNAscan-SE on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "trnascan_se",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "search_mode": config.search_mode,
            "score_threshold": config.score_threshold,
            "pseudogene_check": config.pseudogene_check,
            "max_sensitivity": config.max_sensitivity,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    results = [
        TrnascanSESequenceResult(sequence_id=r["sequence_id"], trnas=[TrnaPrediction(**t) for t in r["trnas"]])
        for r in output_data["results"]
    ]
    return TrnascanSEScanOutput(
        metadata={
            "search_mode": config.search_mode,
            "score_threshold": config.score_threshold,
            "trnascan_se_version": output_data.get("trnascan_se_version"),
        },
        results=results,
    )
