"""Boltz-2 on the colabfold backend: folds the host's AlphaFold 3 job with ``cf-af3 --model=boltz2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job on the resident ``cf-af3`` server, with the host's Boltz-2 settings as ``cf-af3`` flags.

    Every setting is passed, never left to ``cf-af3``'s default, so each means what it means on the
    reference backend. The sampler is Boltz-2's own (Euler steps on the Karras schedule), where
    ``cf-af3`` defaults to another. A trunk pass reads every MSA row, as Boltz-2 does, unless
    ``subsample_msa`` asks for a fresh draw of ``num_subsampled_msa`` rows each pass.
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
