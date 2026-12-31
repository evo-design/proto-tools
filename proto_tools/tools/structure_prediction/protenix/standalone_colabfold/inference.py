"""Protenix colabfold worker using ``cf-af3 --model=protenix2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# 1,024 is cf-af3's flag for Protenix's own draw over its whole pool (16,384 rows); a lower value keeps fewer.
_MSA_ROWS = 1024


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold a job on the resident ``cf-af3`` server with explicit Protenix v2 settings.

    Passes every sampling flag explicitly (Euler steps on the Karras schedule, step scale 1.5) to
    match the reference backend. ``--recycles`` is ``num_pairformer_cycles - 1`` because ``cf-af3``
    counts recycles after the first Pairformer pass whereas Protenix counts total passes.
    """
    flags = [
        f"--seeds={','.join(str(seed) for seed in input_dict['seeds'])}",
        f"--recycles={input_dict['num_pairformer_cycles'] - 1}",
        f"--steps={input_dict['num_diffusion_steps']}",
        f"--samples={input_dict['num_diffusion_samples']}",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        f"--max-msa={_MSA_ROWS}",
        "--save-pde",
    ]
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="protenix",
        binary="cf-af3",
        model="protenix2",
        device=input_dict["device"],
        flags=flags,
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
