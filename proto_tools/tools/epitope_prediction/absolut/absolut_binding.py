"""Absolut! lattice binding of CDR-H3 sequences to a library antigen."""

import logging
import re
from pathlib import Path
from typing import Any, ClassVar

from pydantic import BaseModel, Field, field_validator

from proto_tools.tools.tool_registry import tool
from proto_tools.utils import BaseConfig, BaseToolInput, BaseToolOutput, ConfigField, InputField, ToolInstance
from proto_tools.utils.device import RemoteDevice
from proto_tools.utils.sequence import PROTEIN_AMINO_ACIDS
from proto_tools.utils.tool_io import Metrics, MetricSpec

logger = logging.getLogger(__name__)

# Absolut! threads an 11-residue window (a 10-bond receptor) of each CDR-H3 onto the antigen
# lattice and skips any sequence shorter than that, so shorter input is rejected up front.
SLIDE_LENGTH = 11

# Absolut! caps the repertoire option at 50 threads (MAX_ALLOWED_THREADS in delimain.cpp).
_MAX_THREADS = 50

_STANDARD_AMINO_ACIDS = frozenset(PROTEIN_AMINO_ACIDS)

# Library antigens are named <PDB>_<chains>, optionally with a discretization suffix
# (e.g. 1FBI_X, 1CZ8_VW, 7MZF_A_FuC_5.25); membership is checked against listAntigens at run time.
_ANTIGEN_ID = re.compile(r"^[A-Za-z0-9]{4}_[A-Za-z0-9_.]+$")


class AbsolutSlide(BaseModel):
    """Best lattice binding of one 11-residue window of a CDR-H3.

    Attributes:
        sequence (str): The 11-residue window.
        start (int): 1-indexed position of the window's first residue in the CDR-H3.
        energy (float): Lowest binding energy of the window over all lattice poses.
        structures (list[str]): Every pose reaching that energy, as Absolut!
            ``<start lattice position>-<moves>`` codes.
    """

    sequence: str = Field(title="Window", description="The 11-residue CDR-H3 window.")
    start: int = Field(title="Start", description="1-indexed start of the window in the CDR-H3.")
    energy: float = Field(title="Energy", description="Lowest binding energy of the window (lower binds tighter).")
    structures: list[str] = Field(
        title="Structures",
        description="Every optimal pose as an Absolut! '<position>-<moves>' code.",
    )


class AbsolutBinding(Metrics):
    """Lattice binding of one CDR-H3 to the configured antigen.

    The CDR-H3 binds through its best window: the 11-residue slide with the lowest energy.

    Metrics documented in ``metric_spec``:
        binding_energy (float): Energy of the best window, in Absolut!'s Miyazawa-Jernigan
            energy units. Lower is tighter binding.

    Attributes:
        cdr3 (str): The scored CDR-H3 sequence.
        best_slide (AbsolutSlide): The window Absolut! flags as best, the one with the lowest energy.
        slides (list[AbsolutSlide]): Every window, ordered by start position.
    """

    metric_spec: ClassVar[dict[str, MetricSpec]] = {
        "binding_energy": {
            "description": "Energy of the best 11-residue window (Miyazawa-Jernigan units).",
            "availability": "always",
            "type": "float",
            "min": None,
            "max": None,
            "unit": None,
            "better_values_are": "lower",
        },
    }
    primary_metric: str | None = Field(
        default="binding_energy",
        title="Primary Metric",
        description="Headline metric used to rank results.",
    )

    cdr3: str = Field(title="CDR-H3", description="The scored CDR-H3 sequence.")
    best_slide: AbsolutSlide = Field(title="Best Window", description="The window with the lowest energy.")
    slides: list[AbsolutSlide] = Field(title="Windows", description="Every window, ordered by start position.")


class AbsolutBindingInput(BaseToolInput):
    """Input for Absolut! lattice binding.

    Attributes:
        cdr3_sequences (list[str]): CDR-H3 amino-acid sequences of at least 11 standard residues.
            A single string is normalized to a one-element list.
    """

    cdr3_sequences: list[str] = InputField(
        title="CDR-H3 Sequences",
        description="CDR-H3 sequences (>= 11 standard residues) to bind to the antigen.",
    )

    @field_validator("cdr3_sequences", mode="before")
    @classmethod
    def _normalize_to_list(cls, value: Any) -> Any:
        """Normalize a single sequence string into a one-element list."""
        if isinstance(value, str):
            return [value]
        return value

    @field_validator("cdr3_sequences")
    @classmethod
    def _validate_sequences(cls, sequences: list[str]) -> list[str]:
        """Require non-empty input of standard-alphabet sequences long enough to slide."""
        if not sequences:
            raise ValueError("cdr3_sequences must contain at least one sequence")
        for index, sequence in enumerate(sequences):
            invalid = sorted(set(sequence) - _STANDARD_AMINO_ACIDS)
            if invalid:
                raise ValueError(
                    f"cdr3_sequences[{index}]={sequence!r} has non-standard residue(s) {invalid}; "
                    "only the 20 standard uppercase amino acids are accepted"
                )
            if len(sequence) < SLIDE_LENGTH:
                raise ValueError(
                    f"cdr3_sequences[{index}]={sequence!r} has length {len(sequence)}; Absolut! needs at "
                    f"least {SLIDE_LENGTH} residues and silently skips shorter CDR-H3s"
                )
        return sequences


class AbsolutBindingConfig(BaseConfig):
    """Configuration for Absolut! lattice binding.

    Attributes:
        antigen (str): Absolut! library antigen ID, e.g. ``1FBI_X``. Its precomputed
            ``Structures`` file must be staged (see the toolkit's SETUP.md).
        num_threads (int): Threads for Absolut!'s repertoire mode. Does not change results.
        absolut_dir (str | None): Local Absolut! install root holding ``Structures/``;
            overrides ``$ABSOLUT_HOME`` and the managed cache.
    """

    antigen: str = ConfigField(
        default="1FBI_X",
        title="Antigen",
        description="Absolut! library antigen ID (e.g. 1FBI_X); its Structures file must be staged.",
    )
    num_threads: int = ConfigField(
        default=1,
        ge=1,
        le=_MAX_THREADS,
        title="Threads",
        description="Threads for Absolut! repertoire mode; results do not depend on it.",
        include_in_key=False,
    )
    absolut_dir: str | None = ConfigField(
        default=None,
        title="Absolut! Directory",
        description="Local Absolut! install root with Structures/; overrides $ABSOLUT_HOME.",
    )

    @field_validator("antigen")
    @classmethod
    def _validate_antigen(cls, antigen: str) -> str:
        """Require the <PDB>_<chains> spelling of a library antigen ID."""
        if not _ANTIGEN_ID.match(antigen):
            raise ValueError(
                f"antigen={antigen!r} is not an Absolut! library ID such as '1FBI_X' (<PDB>_<chains>); "
                "`AbsolutNoLib listAntigens` prints the library"
            )
        return antigen

    def remote_unsupported_reason(self, device: RemoteDevice) -> str | None:  # noqa: ARG002 - registry contract
        """A local install directory (``absolut_dir``) is not present on a remote worker."""
        if self.absolut_dir:
            return "absolut_dir points to a local Absolut! install not available remotely; unset it."
        return None


class AbsolutBindingOutput(BaseToolOutput):
    """Output from Absolut! lattice binding.

    Attributes:
        antigen (str): The antigen every CDR-H3 was bound to.
        bindings (list[AbsolutBinding]): One result per input CDR-H3, index-aligned with the inputs.
    """

    antigen: str = Field(title="Antigen", description="Absolut! library antigen the CDR-H3s were bound to.")
    bindings: list[AbsolutBinding] = Field(
        default_factory=list,
        title="Bindings",
        description="One binding result per input CDR-H3, index-aligned with the inputs.",
    )

    def __len__(self) -> int:
        """Number of CDR-H3s bound."""
        return len(self.bindings)

    def __getitem__(self, index: int) -> AbsolutBinding:
        """Get one CDR-H3's binding by index."""
        return self.bindings[index]

    @property
    def output_format_options(self) -> list[str]:
        """Valid file formats for exporting the bindings."""
        return ["csv", "json"]

    @property
    def output_format_default(self) -> str:
        """Default export file format."""
        return "csv"

    def _export_output(self, export_path: str | Path, file_format: str) -> None:
        """Write one row per CDR-H3 window to ``export_path``."""
        path = Path(export_path).with_suffix(f".{file_format}")
        if file_format == "json":
            path.write_text(self.model_dump_json(indent=2))
            return
        if file_format != "csv":
            raise ValueError(f"Invalid file format: {file_format}")

        import csv

        columns = ["antigen", "cdr3", "slide", "start", "energy", "best", "structures"]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for binding in self.bindings:
                for slide in binding.slides:
                    writer.writerow(
                        {
                            "antigen": self.antigen,
                            "cdr3": binding.cdr3,
                            "slide": slide.sequence,
                            "start": slide.start,
                            "energy": slide.energy,
                            "best": slide.start == binding.best_slide.start,
                            "structures": ";".join(slide.structures),
                        }
                    )


def binding_from_slides(cdr3: str, slides: list[dict[str, Any]]) -> AbsolutBinding:
    """Build one CDR-H3's binding from its per-window records.

    Args:
        cdr3 (str): The CDR-H3 the windows were cut from.
        slides (list[dict[str, Any]]): Records with ``sequence``, ``start`` (1-indexed),
            ``energy``, ``best`` (Absolut!'s best-window flag) and ``structures``, in any order.

    Returns:
        AbsolutBinding: Windows ordered by start, with the flagged window as best.

    Raises:
        ValueError: If the windows do not tile the CDR-H3 as Absolut! cuts it, or the flagged
            best window is not exactly one window at the lowest energy.
    """
    flagged = [slide["start"] for slide in slides if slide["best"]]
    ordered = sorted(
        (AbsolutSlide(**{key: value for key, value in slide.items() if key != "best"}) for slide in slides),
        key=lambda slide: slide.start,
    )
    expected = len(cdr3) - SLIDE_LENGTH + 1
    if [slide.start for slide in ordered] != list(range(1, expected + 1)):
        raise ValueError(
            f"Absolut! returned windows starting at {[slide.start for slide in ordered]} for {cdr3!r}; "
            f"expected one per start 1..{expected}"
        )
    for slide in ordered:
        if cdr3[slide.start - 1 : slide.start - 1 + SLIDE_LENGTH] != slide.sequence:
            raise ValueError(f"Absolut! window {slide.sequence!r} does not match {cdr3!r} at {slide.start}")
    lowest = min(slide.energy for slide in ordered)
    if len(flagged) != 1 or ordered[flagged[0] - 1].energy != lowest:
        raise ValueError(f"Absolut! flagged windows {flagged} as best for {cdr3!r}; expected one at energy {lowest}")
    best = ordered[flagged[0] - 1]
    return AbsolutBinding(cdr3=cdr3, best_slide=best, slides=ordered, binding_energy=best.energy)


def example_input() -> AbsolutBindingInput:
    """Minimal valid input for testing and examples."""
    return AbsolutBindingInput(cdr3_sequences=["CARAAHKLARIPK", "CARDIVTTWPYYAMDYW"])


@tool(
    key="absolut-binding",
    local_only=(
        "absolut-binding requires a local Absolut! install, whose Inven2 license forbids "
        "distribution outside the licensee's organization. Run locally with device='cpu'."
    ),
    label="Absolut! Binding",
    category="epitope_prediction",
    input_class=AbsolutBindingInput,
    config_class=AbsolutBindingConfig,
    output_class=AbsolutBindingOutput,
    description="Bind CDR-H3 sequences to an Absolut! lattice antigen and report binding energies",
    metrics_class=AbsolutBinding,
    example_input=example_input,
    uses_gpu=False,
    cacheable=True,
    iterable_input_fields=["cdr3_sequences"],
    iterable_output_field="bindings",
    max_chunk_size=4096,
)
def run_absolut_binding(
    inputs: AbsolutBindingInput,
    config: AbsolutBindingConfig,
    instance: Any = None,
) -> AbsolutBindingOutput:
    """Bind CDR-H3 sequences to a lattice antigen with the Absolut! simulator.

    Absolut! cuts each CDR-H3 into overlapping 11-residue windows and, for each window, finds the
    lowest-energy pose over every precomputed lattice structure around the antigen. The CDR-H3's
    binding energy is that of its best window. The calculation is exact and deterministic: it is
    a model of binding on a lattice, not a prediction of real affinity.

    Args:
        inputs (AbsolutBindingInput): CDR-H3 sequences to bind.
        config (AbsolutBindingConfig): Antigen, thread count and install location.
        instance (Any): Optional ToolInstance for subprocess execution.

    Returns:
        AbsolutBindingOutput: One binding per CDR-H3, index-aligned with the inputs.

    Example:
        >>> out = run_absolut_binding(AbsolutBindingInput(cdr3_sequences=["CARAAHKLARIPK"]))
        >>> out.bindings[0].best_slide.sequence
        'ARAAHKLARIP'
    """
    logger.debug("Using local venv for Absolut! binding")
    output_data = ToolInstance.dispatch(
        "absolut",
        {
            "operation": "bind",
            "cdr3_sequences": inputs.cdr3_sequences,
            "antigen": config.antigen,
            "num_threads": config.num_threads,
            "absolut_dir": config.absolut_dir,
            "device": "cpu",
        },
        instance=instance,
        config=config,
    )

    slides_by_cdr3: dict[str, list[dict[str, Any]]] = output_data["slides"]
    bindings = []
    for cdr3 in inputs.cdr3_sequences:
        if cdr3 not in slides_by_cdr3:
            raise ValueError(f"Absolut! returned no binding for CDR-H3 {cdr3!r}")
        bindings.append(binding_from_slides(cdr3, slides_by_cdr3[cdr3]))

    return AbsolutBindingOutput(
        antigen=config.antigen,
        bindings=bindings,
        metadata={"antigen": config.antigen, "num_sequences": len(inputs.cdr3_sequences)},
    )
