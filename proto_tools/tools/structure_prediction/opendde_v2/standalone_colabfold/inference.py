"""OpenDDE-v2 colabfold worker using ``cf-af3 --model=opendde_v2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# OpenDDE's own MSA draw: a fresh draw of 1,280 rows each trunk pass, which the server takes at its start.
_MSA_ROWS = 1280
_SERVER_FLAGS = ("--msa-draw=pass",)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold a job on the resident ``cf-af3`` server with explicit OpenDDE-v2 settings.

    Passes every sampling flag explicitly (Euler steps on the Karras schedule, step scale 1.5) to
    match the reference backend. ``--recycles`` is ``num_cycles - 1`` because ``cf-af3`` counts
    recycles after the first trunk pass whereas OpenDDE-v2 counts total passes.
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
        toolkit="opendde_v2",
        binary="cf-af3",
        model="opendde_v2",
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
