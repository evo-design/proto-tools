"""AlphaFold 3 on the colabfold backend: folds the host's AlphaFold 3 job with ``cf-af3 --model=af3``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

_TERMS = "https://github.com/google-deepmind/alphafold3/blob/main/WEIGHTS_TERMS_OF_USE.md"

# AlphaFold 3's own run: 200 denoising steps, and a fresh draw of 1,024 MSA rows each trunk pass.
_STEPS, _MSA_ROWS = 200, 1024

# The server downloads the parameters only once their terms are accepted, and takes the MSA draw at its start.
_SERVER_FLAGS = ("--accept-model-terms=alphafold3", "--msa-draw=pass")

_terms_logged = False


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job on the resident ``cf-af3`` server, with the host's AlphaFold 3 settings as ``cf-af3`` flags.

    Every setting is passed, never left to ``cf-af3``'s default, so each means what it means on the
    reference backend. The sampler is AlphaFold 3's own (Euler steps on the Karras schedule), where
    ``cf-af3`` defaults to another, and so is the MSA draw.
    """
    global _terms_logged  # once per worker
    if not _terms_logged:
        logger.info("AlphaFold 3's parameters are used under DeepMind's terms: %s", _TERMS)
        _terms_logged = True
    flags = [
        f"--seeds={','.join(str(seed) for seed in input_dict['seeds'])}",
        f"--recycles={input_dict['num_recycles']}",
        f"--steps={_STEPS}",
        f"--samples={input_dict['num_diffusion_samples']}",
        "--step-scale=1.5",
        "--update=euler",
        "--schedule=karras",
        f"--max-msa={_MSA_ROWS}",
    ]
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="alphafold3",
        binary="cf-af3",
        model="af3",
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
