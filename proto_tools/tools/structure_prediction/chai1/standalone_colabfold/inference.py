"""Chai-1 colabfold worker using ``cf-af3 --model=chai1``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# 1,024 is cf-af3's flag for Chai-1's whole alignment (16,384 rows); a lower value keeps fewer.
_MSA_ROWS = 1024


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold a job on the resident ``cf-af3`` server with explicit Chai-1 settings.

    Passes every sampling flag explicitly—including chai-lab's second-order Euler/Heun sampler on
    the Karras schedule—to match the reference backend. Recycles count trunk passes on both
    backends, and each seed runs one trunk sample.
    """
    flags = [
        f"--seeds={','.join(str(seed) for seed in input_dict['seeds'])}",
        f"--recycles={input_dict['num_trunk_recycles']}",
        f"--steps={input_dict['num_diffn_timesteps']}",
        f"--samples={input_dict['num_diffn_samples']}",
        "--chai-second-order",
        "--update=euler",
        "--schedule=karras",
        f"--max-msa={_MSA_ROWS}",
    ]
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="chai1",
        binary="cf-af3",
        model="chai1",
        device=input_dict["device"],
        flags=flags,
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
