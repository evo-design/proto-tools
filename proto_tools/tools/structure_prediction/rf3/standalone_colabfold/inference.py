"""RoseTTAFold3 colabfold worker using ``cf-af3 --model=rosettafold3``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# RF3's own MSA draw: a fresh draw of 1,024 rows each trunk pass, which the server takes at its start.
_MSA_ROWS = 1024
_SERVER_FLAGS = ("--msa-draw=pass",)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold a job on the resident ``cf-af3`` server with explicit RoseTTAFold3 settings.

    Passes every sampling flag explicitly (Euler steps on the Karras schedule, step scale 1.5) to
    match the reference backend. Both ``--recycles`` and ``--steps`` are decremented by 1:
    ``cf-af3`` counts recycles after the first trunk pass (RF3 counts total passes) and counts
    denoising steps (RF3's ``num_steps`` counts noise levels).
    """
    flags = [
        f"--seed={input_dict['seed']}",
        f"--recycles={input_dict['n_recycles'] - 1}",
        f"--steps={input_dict['num_steps'] - 1}",
        f"--samples={input_dict['diffusion_batch_size']}",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        f"--max-msa={_MSA_ROWS}",
        "--save-pde",
    ]
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="rf3",
        binary="cf-af3",
        model="rosettafold3",
        device=input_dict["device"],
        server_flags=_SERVER_FLAGS,
        flags=flags,
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
