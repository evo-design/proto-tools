"""Find CRISPR guide target and off-target sites with mismatches in a reference genome using Cas-OFFinder."""

import logging
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField
from proto_tools.utils.tool_instance import ToolInstance

logger = logging.getLogger(__name__)

_IUPAC_DNA = frozenset("ACGTRYSWKMBDHVN")


# ============================================================================
# Data Models
# ============================================================================
class CasOffinderSite(BaseModel):
    """One genomic site matching a guide within the mismatch limit.

    Attributes:
        chromosome (str): FASTA record ID (first word of the header) holding the site.
        start (int): Leftmost base of the site on the plus strand, 1-indexed.
        end (int): Rightmost base of the site on the plus strand, 1-indexed, inclusive.
        strand (Literal['+', '-']): Strand the guide and PAM match.
        site_sequence (str): Site sequence including the PAM, read on ``strand``; mismatches in lowercase.
        mismatches (int): Mismatches between guide and protospacer.
    """

    chromosome: str = Field(title="Chromosome", description="FASTA record ID holding the site")
    start: int = Field(title="Start", description="Leftmost base on the plus strand, 1-indexed")
    end: int = Field(title="End", description="Rightmost base on the plus strand, 1-indexed inclusive")
    strand: Literal["+", "-"] = Field(title="Strand", description="Strand the guide and PAM match")
    site_sequence: str = Field(
        title="Site Sequence", description="Protospacer plus PAM on the matched strand; mismatches lowercase"
    )
    mismatches: int = Field(title="Mismatches", description="Guide-protospacer mismatches")


class CasOffinderGuideResult(BaseModel):
    """All sites found for one guide.

    Attributes:
        guide (str): The normalized guide protospacer.
        sites (list[CasOffinderSite]): Matching sites, fewest mismatches first.
    """

    guide: str = Field(title="Guide", description="Normalized guide protospacer")
    sites: list[CasOffinderSite] = Field(
        default_factory=list, title="Sites", description="Matching sites, fewest mismatches first"
    )

    @property
    def num_sites(self) -> int:
        """Number of sites within the mismatch limit, on-target included."""
        return len(self.sites)

    def count_by_mismatches(self) -> dict[int, int]:
        """Number of sites at each mismatch count."""
        counts: dict[int, int] = {}
        for site in self.sites:
            counts[site.mismatches] = counts.get(site.mismatches, 0) + 1
        return dict(sorted(counts.items()))


# Input:
class CasOffinderSearchInput(BaseToolInput):
    """Guide protospacers and a local reference genome to search.

    ``guides`` holds protospacers only, without the PAM. All guides in one call
    must have the same length. RNA ``U`` is read as ``T``. ``reference_fasta``
    is one uncompressed FASTA file or a directory of ``.fa``/``.fasta``/``.fna``
    files.

    Attributes:
        guides (list[str]): PAM-free guide protospacers.
        reference_fasta (str): Local uncompressed FASTA file or directory.
    """

    guides: list[str] = InputField(
        title="Guide Protospacers",
        description="PAM-free guide DNA/RNA protospacers; all must have the same length",
        min_length=1,
    )
    reference_fasta: str = InputField(
        title="Reference FASTA", description="Local uncompressed FASTA file or directory of FASTA files"
    )

    @field_validator("guides", mode="before")
    @classmethod
    def _normalize_guides(cls, value: Any) -> Any:
        """Wrap one guide, uppercase, read U as T, check IUPAC letters and equal lengths."""
        if isinstance(value, str):
            value = [value]
        if not isinstance(value, list) or not all(isinstance(g, str) for g in value):
            return value
        guides = ["".join(g.split()).upper().replace("U", "T") for g in value]
        for i, guide in enumerate(guides):
            if not guide:
                raise ValueError(f"guides[{i}] is empty")
            bad = set(guide) - _IUPAC_DNA
            if bad:
                raise ValueError(f"guides[{i}] has non-IUPAC characters: {''.join(sorted(bad))}")
        if len({len(g) for g in guides}) > 1:
            raise ValueError("all guides in one Cas-OFFinder search must have the same length")
        return guides

    def __len__(self) -> int:
        return len(self.guides)


# Output:
class CasOffinderSearchOutput(BaseToolOutput):
    """Output of a Cas-OFFinder search.

    Attributes:
        results (list[CasOffinderGuideResult]): One entry per guide, in input order.
    """

    results: list[CasOffinderGuideResult] = Field(
        default_factory=list, title="Results", description="Per-guide matching sites, in input order"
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
        columns = ["guide", *CasOffinderSite.model_fields]
        rows = [{"guide": r.guide, **site.model_dump()} for r in self.results for site in r.sites]
        df = pd.DataFrame(rows, columns=columns)
        if file_format == "csv":
            df.to_csv(path, index=False)
        elif file_format == "json":
            df.to_json(path, orient="records", indent=2)
        else:
            raise ValueError(f"Unsupported format: {file_format}")


# Config:
class CasOffinderSearchConfig(BaseConfig):
    """Configuration for Cas-OFFinder.

    Attributes:
        pam (str): IUPAC PAM motif, without protospacer bases. Default ``NGG`` (SpCas9);
            use ``NRG`` to include NAG sites, or ``TTTV`` with ``pam_side='five_prime'`` for Cas12a.
        pam_side (Literal['three_prime', 'five_prime']): PAM position relative to the protospacer.
        max_mismatches (int): Report sites with at most this many guide mismatches. Default 3.
        num_threads (int): OpenCL CPU threads; 0 uses every CPU the process may run on.
    """

    pam: str = ConfigField(title="PAM", default="NGG", description="IUPAC PAM motif without protospacer bases")
    pam_side: Literal["three_prime", "five_prime"] = ConfigField(
        title="PAM Side", default="three_prime", description="PAM position relative to the protospacer"
    )
    max_mismatches: int = ConfigField(
        title="Maximum Mismatches", default=3, ge=0, description="Inclusive guide-protospacer mismatch limit"
    )
    num_threads: int = ConfigField(
        title="Threads",
        default=0,
        ge=0,
        include_in_key=False,
        description="OpenCL CPU threads; 0 uses every CPU available to the process",
    )

    @field_validator("pam", mode="before")
    @classmethod
    def _normalize_pam(cls, value: Any) -> Any:
        """Uppercase the PAM and check it is non-empty IUPAC DNA."""
        if not isinstance(value, str):
            return value
        pam = value.strip().upper().replace("U", "T")
        if not pam or set(pam) - _IUPAC_DNA:
            raise ValueError(f"pam must be a non-empty IUPAC DNA motif, got {value!r}")
        return pam


# ============================================================================
# Tool Implementation
# ============================================================================
def example_input() -> Any:
    """Minimal valid input for testing and examples: the EMX1 guide against a small synthetic reference."""
    return CasOffinderSearchInput(
        guides=["GAGTCCGAGCAGAAGAAGAA"],
        reference_fasta=str(Path(__file__).parent / "example_reference.fasta"),
    )


@tool(
    key="cas-offinder-search",
    local_only=(
        "cas-offinder-search scans a reference genome on your own disk, which is not available on a remote worker. "
        "Run locally with device='cpu'."
    ),
    label="Cas-OFFinder Off-Target Search",
    category="sequence_alignment",
    input_class=CasOffinderSearchInput,
    config_class=CasOffinderSearchConfig,
    output_class=CasOffinderSearchOutput,
    description="Find CRISPR guide target and off-target sites with up to N mismatches using Cas-OFFinder",
    example_input=example_input,
    iterable_input_fields=["guides"],
    iterable_output_field="results",
    max_chunk_size=None,
    cacheable=True,
)
def run_cas_offinder_search(
    inputs: CasOffinderSearchInput, config: CasOffinderSearchConfig, instance: Any = None
) -> CasOffinderSearchOutput:
    """Find every site in a reference where each guide plus the PAM matches within the mismatch limit.

    The PAM must match exactly (IUPAC codes allowed); mismatches are counted in
    the protospacer only. All guides are searched in one genome pass.

    Args:
        inputs (CasOffinderSearchInput): Guides and the reference FASTA.
        config (CasOffinderSearchConfig): PAM, PAM side and mismatch limit.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        CasOffinderSearchOutput: One result per guide with its sites, fewest mismatches first.

    Examples:
        >>> result = run_cas_offinder_search(
        ...     CasOffinderSearchInput(guides=["GAGTCCGAGCAGAAGAAGAA"], reference_fasta="/data/hg38.fa"),
        ...     CasOffinderSearchConfig(max_mismatches=4),
        ... )
        >>> counts = result.results[0].count_by_mismatches()  # {mismatches: number of sites}
    """
    reference = Path(inputs.reference_fasta).expanduser()
    if not reference.exists():
        raise FileNotFoundError(f"reference_fasta not found: {reference}")
    logger.debug("Running Cas-OFFinder for %d guides", len(inputs.guides))
    output_data = ToolInstance.dispatch(
        "cas_offinder",
        {
            "device": "cpu",
            "guides": inputs.guides,
            "reference_fasta": str(reference.resolve()),
            "pam": config.pam,
            "pam_side": config.pam_side,
            "max_mismatches": config.max_mismatches,
            "num_threads": config.num_threads,
        },
        instance=instance,
        config=config,
    )
    results = [
        CasOffinderGuideResult(guide=r["guide"], sites=[CasOffinderSite(**s) for s in r["sites"]])
        for r in output_data["results"]
    ]
    return CasOffinderSearchOutput(
        metadata={
            "pam": config.pam,
            "pam_side": config.pam_side,
            "max_mismatches": config.max_mismatches,
            "cas_offinder_version": output_data.get("cas_offinder_version"),
        },
        results=results,
    )
