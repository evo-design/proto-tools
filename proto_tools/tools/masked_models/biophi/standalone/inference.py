"""BioPhi Sapiens humanization and OASis humanness worker."""

import json
import os
import sys
from typing import Any

from standalone_helpers import StatusCounter, get_logger, require_weights_dir

logger = get_logger(__name__)

# setup.sh decompresses the OASis peptide database (Zenodo 5164685) to this name in the weights dir.
OASIS_DB_NAME = "OASis_9mers_v1.db"


def _chain(sequence: str | None, scheme: str, cdr_definition: str) -> Any:
    """Number one variable-region chain with abnumber (ANARCI), or return None."""
    if sequence is None:
        return None
    from abnumber import Chain  # type: ignore[import-not-found]

    return Chain(sequence, scheme=scheme, cdr_definition=cdr_definition)


def _humanize_chain(chain: Any, params: Any) -> dict[str, Any] | None:
    """Run BioPhi's Sapiens humanization on one chain and summarize the mutations."""
    if chain is None:
        return None
    from biophi.humanization.methods.humanization import humanize_chain  # type: ignore[import-not-found]

    result = humanize_chain(chain, params=params)
    humanized = result.humanized_chain
    mutations = [
        {"position": pos.format(), "parental": aa, "humanized": humanized.positions[pos]}
        for pos, aa in chain.positions.items()
        if humanized.positions.get(pos) != aa
    ]
    if len(mutations) != result.num_mutations():
        raise RuntimeError(f"biophi: mutation count {len(mutations)} disagrees with BioPhi's {result.num_mutations()}")
    return {
        "chain_type": chain.chain_type,
        "parental_sequence": chain.seq,
        "humanized_sequence": humanized.seq,
        "mutations": mutations,
    }


def humanize(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Humanize each (VH, VL) pair with Sapiens."""
    from biophi.humanization.methods.humanization import SapiensHumanizationParams

    params = SapiensHumanizationParams(
        scheme=input_dict["scheme"],
        cdr_definition=input_dict["cdr_definition"],
        iterations=input_dict["iterations"],
        humanize_cdrs=input_dict["humanize_cdrs"],
        backmutate_vernier=input_dict["backmutate_vernier"],
    )
    results = []
    for heavy, light in StatusCounter(logger, "Humanizing antibody %d/%d", input_dict["antibodies"]):
        chains = [_chain(seq, params.scheme, params.cdr_definition) for seq in (heavy, light)]
        results.append([_humanize_chain(chain, params) for chain in chains])
    return {"results": results}


def _oasis_db_path() -> str:
    """Return the decompressed OASis database that setup.sh provisioned."""
    path = os.path.join(require_weights_dir("biophi"), OASIS_DB_NAME)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"biophi: OASis database not found at {path}; re-run standalone/setup.sh")
    return path


def _chain_humanness(humanness: Any, min_fraction: float) -> dict[str, Any] | None:
    """Summarize BioPhi's ChainHumanness for one chain."""
    if humanness is None:
        return None
    return {
        "chain_type": humanness.chain.chain_type,
        "oasis_identity": float(humanness.get_oasis_identity(min_fraction)),
        "oasis_percentile": float(humanness.get_oasis_percentile(min_fraction)),
        "germline_content": humanness.num_germline_residues / len(humanness.chain),
        "num_peptides": int(humanness.get_num_peptides()),
        "num_human_peptides": int(humanness.get_num_human_peptides(min_fraction)),
        "v_germline": humanness.v_germline_names[0],
        "j_germline": humanness.j_germline_names[0],
    }


def oasis(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Score OASis humanness of each (VH, VL) pair."""
    from biophi.humanization.methods.humanness import (  # type: ignore[import-not-found]
        OASisParams,
        get_antibody_humanness,
    )

    min_fraction = input_dict["min_fraction_subjects"]
    params = OASisParams(oasis_db_path=_oasis_db_path(), min_fraction_subjects=min_fraction)
    results = []
    for heavy, light in StatusCounter(logger, "Scoring antibody %d/%d", input_dict["antibodies"]):
        vh, vl = (_chain(seq, input_dict["scheme"], input_dict["cdr_definition"]) for seq in (heavy, light))
        humanness = get_antibody_humanness(vh, vl, params)
        results.append(
            {
                "heavy": _chain_humanness(humanness.vh, min_fraction),
                "light": _chain_humanness(humanness.vl, min_fraction),
                "oasis_identity": float(humanness.get_oasis_identity(min_fraction)),
                "oasis_percentile": float(humanness.get_oasis_percentile(min_fraction)),
                "germline_content": float(humanness.get_germline_content()),
            }
        )
    return {"results": results}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker and one-shot execution."""
    operation = input_dict.get("operation")
    if operation == "humanize":
        return humanize(input_dict)
    if operation == "oasis":
        return oasis(input_dict)
    raise ValueError(f"biophi: unknown operation {operation!r}")


def to_device(device: str) -> dict[str, Any]:
    """Sapiens runs on CPU inside BioPhi; nothing to move."""
    return {"success": True, "device": device, "note": "CPU tool"}


def get_memory_stats() -> dict[str, Any]:
    """Report that the worker uses no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"biophi: usage: {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    output_data = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(output_data, f)
