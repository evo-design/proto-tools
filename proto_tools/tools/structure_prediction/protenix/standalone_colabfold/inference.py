"""Protenix on the colabfold backend: folds the host's job with ``cf-af3 --model=protenix2``."""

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
    """Fold one job on the resident ``cf-af3`` server, with the host's Protenix settings as ``cf-af3`` flags.

    Every setting is passed, never left to ``cf-af3``'s default, so each means what it means on the
    reference backend. The sampler is Protenix's own (Euler steps on the Karras schedule, step
    scale 1.5), where ``cf-af3`` defaults to another. ``cf-af3`` counts recycles after the first
    Pairformer pass where Protenix counts every pass, so the flag is one lower. Protenix keeps its
    own MSA draw, a random row count each pass.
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
