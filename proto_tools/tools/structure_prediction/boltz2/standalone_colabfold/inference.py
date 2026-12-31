"""Boltz-2 colabfold worker using ``cf-af3 --model=boltz2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold a job on the resident ``cf-af3`` server with explicit Boltz-2 settings.

    Passes every sampling flag explicitly (including Euler updates on the Karras schedule) to match
    the reference Boltz-2 backend rather than ``cf-af3`` defaults. Each trunk pass reads all MSA
    rows unless ``subsample_msa`` enables per-pass subsampling to ``num_subsampled_msa`` rows.
    """
    flags = [
        f"--seed={input_dict['seed']}",
        f"--recycles={input_dict['recycling_steps']}",
        f"--steps={input_dict['sampling_steps']}",
        f"--samples={input_dict['diffusion_samples']}",
        f"--step-scale={input_dict['step_scale']}",
        "--update=euler",
        "--schedule=karras",
        "--save-pde",
    ]
    if input_dict["subsample_msa"]:
        flags.append(f"--max-msa={input_dict['num_subsampled_msa']}")
    samples: list[dict[str, Any]] = fold(
        input_dict["job"], toolkit="boltz2", binary="cf-af3", model="boltz2", device=input_dict["device"], flags=flags
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
