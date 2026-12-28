"""RoseTTAFold3 on the colabfold backend: folds the host's job with ``cf-af3 --model=rosettafold3``."""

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
    """Fold one job on the resident ``cf-af3`` server, with the host's RF3 settings as ``cf-af3`` flags.

    Every setting is passed, never left to ``cf-af3``'s default, so each means what it means on the
    reference backend. The sampler is RF3's own (Euler steps on the Karras schedule, step scale 1.5),
    where ``cf-af3`` defaults to another. Both counts are one lower as flags: ``cf-af3`` counts
    recycles after the first trunk pass where RF3 counts every pass, and counts denoising steps
    where RF3's ``num_steps`` counts noise levels, one more than the steps between them.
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
