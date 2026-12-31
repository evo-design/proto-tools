"""AlphaFold2 colabfold worker using ``cf-af2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "model_name", "to_device"]

logger = get_logger(__name__)

# The depths ColabDesign predicts at, which the reference's MSASubsampling reports.
MAX_MSA = 512
MAX_EXTRA = 1024
# AlphaFold 2's masked_msa replace fraction.
MSA_MASK = 0.15


def model_name(model_num: int, num_chains: int) -> str:
    """Map a parameter set index and chain count to the ``cf-af2 --model`` checkpoint name.

    Matches the reference ColabDesign path: monomers use pTM checkpoints and multi-chain complexes
    use AlphaFold-Multimer v3.

    Args:
        model_num (int): AlphaFold 2 parameter set index (1 to 5).
        num_chains (int): Number of chains in the target.

    Returns:
        str: ``model_<N>_multimer_v3`` for complexes, or ``model_<N>_ptm`` for monomers.
    """
    return f"model_{model_num}_multimer_v3" if num_chains > 1 else f"model_{model_num}_ptm"


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job per requested parameter set via the resident ``cf-af2`` server.

    All sampling and MSA flags are passed explicitly rather than relying on ``cf-af2`` defaults so
    behavior matches the reference backend. ``--defaults`` and ``--tolerance`` are omitted so
    multimers keep the requested fixed ``num_recycles`` without early stopping or widened MSA
    depths.

    Because ``--model`` is part of the server signature, switching parameter sets restarts the
    resident server and reloads weights. Results are returned in ``active_models`` order; ranking
    happens on the host. Alignments are passed as separate ``--a3m`` / ``--paired-a3m`` files
    because ``cf-af2`` rejects inline alignments in the job JSON.
    """
    flags = [
        f"--recycles={input_dict['num_recycles']}",
        f"--seed={input_dict['seed']}",
        f"--max-msa={MAX_MSA}",
        f"--max-extra={MAX_EXTRA}",
        f"--msa-mask={MSA_MASK}",
    ]
    samples = []
    for model_num in input_dict["active_models"]:
        folded = fold(
            input_dict["job"],
            toolkit="alphafold2",
            binary="cf-af2",
            model=model_name(model_num, input_dict["num_chains"]),
            device=input_dict["device"],
            flags=flags,
            # cf-af2 has no mmCIF writer on Apple silicon, so both builds write the one format.
            suffix=".pdb",
            input_files={"a3m": input_dict["a3m"], "paired-a3m": input_dict["paired_a3m"]},
        )
        # cf-af2 folds the one model --model names, so each call returns that model's fold alone.
        samples.extend(folded)
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
