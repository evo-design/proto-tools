"""Mol-1 on the colabfold backend: folds the host's job with ``cf-af3 --model=mol1``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# 1,024 is cf-af3's flag for Mol-1's own draw over its whole pool (16,384 rows); a lower value keeps fewer.
_MSA_ROWS = 1024


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job on the resident ``cf-af3`` server, with the host's Mol-1 settings as ``cf-af3`` flags.

    Every setting is passed, never left to ``cf-af3``'s default, so each means what it means on the
    reference backend. The sampler is Mol-1's own (Euler steps on the Karras schedule, step scale
    1.5), where ``cf-af3`` defaults to another. ``cf-af3`` counts recycles after the first trunk
    pass, Mol-1 counts every pass. Each pass draws a random number of MSA rows, as Mol-1 does.
    """
    flags = [
        f"--seed={input_dict['seed']}",
        f"--recycles={input_dict['num_cycles'] - 1}",
        f"--steps={input_dict['num_steps']}",
        f"--samples={input_dict['num_samples']}",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        f"--max-msa={_MSA_ROWS}",
        "--save-pde",
    ]
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="mol1",
        binary="cf-af3",
        model="mol1",
        device=input_dict["device"],
        flags=flags,
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
