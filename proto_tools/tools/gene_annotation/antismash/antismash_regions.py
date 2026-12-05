"""Detect biosynthetic gene cluster regions in bacterial DNA with antiSMASH."""

import logging
import os
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.databases.provision import is_provisioned, provision
from proto_tools.databases.registry import DatasetRegistry, get_dataset_dir
from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.tool_instance import ToolInstance
from proto_tools.utils.tool_io import MissingAssetError

logger = logging.getLogger(__name__)

# Registered dataset (proto_tools/databases/entries/antismash_databases.py) used when ``database`` is left at its default.
DEFAULT_DATABASE = "antismash-databases"
# antiSMASH skips records shorter than this (``--minlength``, default 1000).
MIN_LENGTH = 1000
_DNA_ALPHABET = frozenset("ACGTN")
# Files every antiSMASH database directory holds, checked for a user-supplied path.
_DATABASE_MARKERS = ("pfam", "knownclusterblast", "clusterblast")


# ============================================================================
# Data Models
# ============================================================================
class AntismashCoreGene(BaseModel):
    """A biosynthetic (core) gene antiSMASH's detection rules matched inside a region.

    Attributes:
        locus_tag (str): ``<sequence_id>_<n>`` for the n-th gene prodigal called on the sequence.
        start (int): CDS start on the input sequence, 1-indexed.
        end (int): CDS end on the input sequence, 1-indexed inclusive.
        strand (Literal['+', '-']): CDS strand.
        functions (list[str]): antiSMASH ``gene_functions`` notes, e.g. ``biosynthetic (rule-based-clusters) terpene: phytoene_synt``.
    """

    locus_tag: str = Field(title="Locus Tag", description="<sequence_id>_<n>, the n-th gene prodigal called")
    start: int = Field(title="Start", description="CDS start on the input sequence, 1-indexed")
    end: int = Field(title="End", description="CDS end on the input sequence, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="CDS strand")
    functions: list[str] = Field(
        default_factory=list, title="Functions", description="antiSMASH gene_functions notes for the gene"
    )


class AntismashProtocluster(BaseModel):
    """One protocluster (a single rule's hit) within a region.

    Attributes:
        product (str): Cluster type the rule detects, e.g. ``terpene`` or ``T2PKS``.
        category (str): Product category, e.g. ``terpene``, ``PKS``, ``NRPS``, ``RiPP``.
        start (int): Protocluster start (core plus neighbourhood), 1-indexed.
        end (int): Protocluster end, 1-indexed inclusive.
        core_start (int): Core start (span of the rule's core genes), 1-indexed.
        core_end (int): Core end, 1-indexed inclusive.
    """

    product: str = Field(title="Product", description="Cluster type the rule detects, e.g. terpene or T2PKS")
    category: str = Field(title="Category", description="Product category, e.g. terpene, PKS, NRPS, RiPP")
    start: int = Field(title="Start", description="Protocluster start (with neighbourhood), 1-indexed")
    end: int = Field(title="End", description="Protocluster end, 1-indexed inclusive")
    core_start: int = Field(title="Core Start", description="Start of the rule's core genes, 1-indexed")
    core_end: int = Field(title="Core End", description="End of the rule's core genes, 1-indexed inclusive")


class AntismashKnownClusterHit(BaseModel):
    """A MIBiG cluster KnownClusterBlast ranks as similar to a region.

    Attributes:
        accession (str): MIBiG accession, e.g. ``BGC0000649``.
        description (str): MIBiG compound or cluster description.
        cluster_type (str): MIBiG biosynthetic class of the reference cluster.
        similarity (int): Percent of the reference cluster's genes with a hit in the region, 0-100.
    """

    accession: str = Field(title="Accession", description="MIBiG accession, e.g. BGC0000649")
    description: str = Field(title="Description", description="MIBiG compound or cluster description")
    cluster_type: str = Field(title="Cluster Type", description="MIBiG biosynthetic class of the reference")
    similarity: int = Field(title="Similarity", description="Percent of reference genes hit in the region, 0-100")


class AntismashRegion(BaseModel):
    """One region antiSMASH reports: overlapping protoclusters merged into one locus.

    Attributes:
        region_number (int): 1-based region number within the sequence.
        start (int): Region start, 1-indexed.
        end (int): Region end, 1-indexed inclusive.
        products (list[str]): Cluster types in the region, e.g. ``['terpene']`` or ``['T2PKS']``.
        contig_edge (bool): Whether the region reaches an end of the sequence (possibly truncated).
        protoclusters (list[AntismashProtocluster]): The rule hits making up the region.
        core_genes (list[AntismashCoreGene]): Biosynthetic genes in the region, in sequence order.
        known_cluster_hits (list[AntismashKnownClusterHit]): KnownClusterBlast MIBiG hits, best first;
            empty when KnownClusterBlast is off or finds nothing.
    """

    region_number: int = Field(title="Region Number", description="1-based region number within the sequence")
    start: int = Field(title="Start", description="Region start, 1-indexed")
    end: int = Field(title="End", description="Region end, 1-indexed inclusive")
    products: list[str] = Field(default_factory=list, title="Products", description="Cluster types in the region")
    contig_edge: bool = Field(title="Contig Edge", description="Whether the region reaches an end of the sequence")
    protoclusters: list[AntismashProtocluster] = Field(
        default_factory=list, title="Protoclusters", description="Rule hits making up the region"
    )
    core_genes: list[AntismashCoreGene] = Field(
        default_factory=list, title="Core Genes", description="Biosynthetic genes in the region, in order"
    )
    known_cluster_hits: list[AntismashKnownClusterHit] = Field(
        default_factory=list, title="Known Cluster Hits", description="KnownClusterBlast MIBiG hits, best first"
    )

    @property
    def best_known_cluster(self) -> AntismashKnownClusterHit | None:
        """Top KnownClusterBlast hit (antiSMASH's "most similar known cluster"), or None."""
        return self.known_cluster_hits[0] if self.known_cluster_hits else None


class AntismashSequenceResult(BaseModel):
    """antiSMASH results for one input sequence.

    Attributes:
        sequence_id (str): ID of the input sequence.
        num_genes (int): CDS features prodigal predicted on the sequence.
        regions (list[AntismashRegion]): Regions detected, in sequence order.
    """

    sequence_id: str = Field(title="Sequence ID", description="ID of the input sequence")
    num_genes: int = Field(title="Genes", description="Number of CDS features prodigal predicted")
    regions: list[AntismashRegion] = Field(default_factory=list, title="Regions", description="Detected regions")

    @property
    def products(self) -> list[str]:
        """Cluster types of every region, in sequence order."""
        return [product for region in self.regions for product in region.products]


# Input:
class AntismashRegionsInput(BaseToolInput):
    """Input for antiSMASH region detection.

    Attributes:
        sequences (list[str]): Bacterial DNA sequences (clusters, contigs or genomes) of at least
            1000 nt, each analysed as its own record. Labeled ``seq_0``, ``seq_1``, ... in input order.
    """

    sequences: list[str] = InputField(
        title="Sequences", description="Bacterial DNA sequences (>= 1000 nt), each analysed as one record"
    )

    @field_validator("sequences", mode="before")
    @classmethod
    def _normalize_sequences(cls, value: Any) -> Any:
        """Wrap a single sequence in a list, uppercase, and check the DNA alphabet and length."""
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
            if bad:
                raise ValueError(f"sequence {i} has non-DNA characters: {''.join(sorted(bad))}")
            if len(seq) < MIN_LENGTH:
                raise ValueError(f"sequence {i} is {len(seq)} nt; antiSMASH skips records under {MIN_LENGTH} nt")
            cleaned.append(seq)
        return cleaned


# Output:
class AntismashRegionsOutput(BaseToolOutput):
    """Output of antiSMASH region detection.

    Attributes:
        results (list[AntismashSequenceResult]): One entry per input sequence, in input order.
    """

    results: list[AntismashSequenceResult] = Field(
        default_factory=list, title="Results", description="Per-sequence detected regions, in input order"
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
        rows = []
        for result in self.results:
            for region in result.regions:
                best = region.best_known_cluster
                rows.append(
                    {
                        "sequence_id": result.sequence_id,
                        "region_number": region.region_number,
                        "start": region.start,
                        "end": region.end,
                        "products": ";".join(region.products),
                        "contig_edge": region.contig_edge,
                        "core_genes": ";".join(g.locus_tag for g in region.core_genes),
                        "best_known_cluster": best.accession if best else None,
                        "best_known_cluster_description": best.description if best else None,
                        "best_known_cluster_similarity": best.similarity if best else None,
                    }
                )
        df = pd.DataFrame(rows)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class AntismashRegionsConfig(BaseConfig):
    """Configuration for antiSMASH region detection.

    Attributes:
        database (str): ``"antismash-databases"`` (the provisioned registry dataset) or a path to a
            directory laid out like ``download-antismash-databases`` output.
        strictness (Literal['strict', 'relaxed', 'loose']): Detection rule set
            (``--hmmdetection-strictness``). Default ``relaxed``, as upstream.
        known_cluster_blast (bool): Compare each region against MIBiG with KnownClusterBlast
            (``--cb-knownclusters``). Default True.
        num_threads (int): CPUs (``--cpus``); 0 uses every CPU the process may run on.
    """

    database: str = ConfigField(
        title="Database",
        default=DEFAULT_DATABASE,
        description="'antismash-databases' (provisioned dataset) or a path to an antiSMASH database directory",
    )
    strictness: Literal["strict", "relaxed", "loose"] = ConfigField(
        title="Strictness", default="relaxed", description="Detection rule set: strict, relaxed or loose"
    )
    known_cluster_blast: bool = ConfigField(
        title="KnownClusterBlast", default=True, description="Compare each region with MIBiG clusters"
    )
    num_threads: int = ConfigField(
        title="Threads", default=0, ge=0, include_in_key=False, description="CPUs; 0 uses every CPU available"
    )

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local database directory is not present on a remote worker."""
        if self.database != DEFAULT_DATABASE:
            return (
                f"database={self.database!r} is a local directory, which a remote worker cannot read. "
                f"Use database={DEFAULT_DATABASE!r}, or run locally with device='cpu'."
            )
        return None

    def resolved_database(self) -> Path:
        """Return the database directory, raising MissingAssetError when it is not provisioned.

        Returns:
            Path: antiSMASH database directory.

        Raises:
            MissingAssetError: If the registry dataset is not provisioned or the path is not a database.
        """
        if self.database == DEFAULT_DATABASE:
            directory = get_dataset_dir(DEFAULT_DATABASE)
            if not is_provisioned(DatasetRegistry.get(DEFAULT_DATABASE), directory):
                raise MissingAssetError(
                    "antismash",
                    "database",
                    f"{DEFAULT_DATABASE} is not provisioned at {directory} (~1.2 GB download). Provision it with: "
                    'python -c "from proto_tools.tools.gene_annotation.antismash import '
                    'provision_antismash_databases; provision_antismash_databases()"',
                )
            return directory
        directory = Path(self.database).expanduser().resolve()
        missing = [m for m in _DATABASE_MARKERS if not (directory / m).is_dir()]
        if missing:
            raise MissingAssetError(
                "antismash", "database", f"{directory} lacks antiSMASH folders: {', '.join(missing)}"
            )
        return directory


def provision_antismash_databases(force: bool = False) -> Path:
    """Download and build the ``antismash-databases`` dataset with the antiSMASH tool env.

    The build presses HMM libraries and runs ``antismash --prepare-data``, so the tool env (built
    here on first use) goes on ``PATH`` for the duration. ``--prepare-data`` uses every CPU the
    process may run on.

    Args:
        force (bool): Wipe and rebuild even if the dataset looks provisioned.

    Returns:
        Path: The provisioned database directory.
    """
    instance = ToolInstance("antismash")
    instance.ensure_ready()
    original_path = os.environ.get("PATH", "")
    os.environ["PATH"] = f"{instance.env_path / 'bin'}{os.pathsep}{original_path}"
    try:
        return provision(DEFAULT_DATABASE, force=force)
    finally:
        os.environ["PATH"] = original_path


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Streptomyces griseus carotenoid (MIBiG BGC0000649) and S. coelicolor actinorhodin (BGC0000194) clusters."""
    fasta = Path(__file__).parent / "examples" / "streptomyces_bgcs.fasta"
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
    return AntismashRegionsInput(sequences=sequences)


@tool(
    key="antismash-regions",
    label="antiSMASH Regions",
    category="gene_annotation",
    input_class=AntismashRegionsInput,
    config_class=AntismashRegionsConfig,
    output_class=AntismashRegionsOutput,
    description="Detect biosynthetic gene cluster regions, their types, core genes and closest MIBiG clusters",
    example_input=example_input,
    iterable_input_fields=["sequences"],
    iterable_output_field="results",
    max_chunk_size=16,
    cacheable=True,
)
def run_antismash_regions(
    inputs: AntismashRegionsInput, config: AntismashRegionsConfig, instance: Any = None
) -> AntismashRegionsOutput:
    """Detect biosynthetic gene cluster regions in each sequence with antiSMASH 8.0.4.

    Each sequence is a bacterial record: prodigal predicts its genes, the rule-based HMM
    detection calls protoclusters and merges overlapping ones into regions, and, when
    enabled, KnownClusterBlast ranks MIBiG clusters by how many of their genes have hits in
    the region. antiSMASH runs with ``--minimal`` (detection only, no HTML or per-class
    analysis modules).

    Args:
        inputs (AntismashRegionsInput): DNA sequences.
        config (AntismashRegionsConfig): Database, strictness and KnownClusterBlast settings.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        AntismashRegionsOutput: Per-sequence regions with types, core genes and MIBiG hits.

    Examples:
        >>> result = run_antismash_regions(example_input(), AntismashRegionsConfig())
        >>> result.results[0].products
        ['terpene']
    """
    database = config.resolved_database()
    logger.debug("Running antiSMASH on %d sequences", len(inputs.sequences))
    output_data = ToolInstance.dispatch(
        "antismash",
        {
            "device": "cpu",
            "sequences": inputs.sequences,
            "sequence_ids": [f"seq_{i}" for i in range(len(inputs.sequences))],
            "database": str(database),
            "strictness": config.strictness,
            "known_cluster_blast": config.known_cluster_blast,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    return AntismashRegionsOutput(
        metadata={
            "antismash_version": output_data.get("antismash_version"),
            "strictness": config.strictness,
            "known_cluster_blast": config.known_cluster_blast,
        },
        results=[AntismashSequenceResult(**r) for r in output_data["results"]],
    )
