"""AlphaFold2 on the colabfold backend: folds the host's job with ``cf-af2``."""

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
    """Return the AlphaFold 2 parameter set ``--model`` names for a fold.

    ``cf-af2`` reads the family off the checkpoint name, so a monomer takes the pTM models and a
    complex AlphaFold-Multimer v3, as the reference's ColabDesign path picks them by chain count.

    Args:
        model_num (int): AlphaFold 2 parameter set, 1 to 5.
        num_chains (int): Chains in the complex.

    Returns:
        str: ``model_<N>_multimer_v3`` for a complex, else ``model_<N>_ptm``.
    """
    return f"model_{model_num}_multimer_v3" if num_chains > 1 else f"model_{model_num}_ptm"


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job once per parameter set on the resident ``cf-af2`` server, settings as flags.

    Every setting is passed, never left to ``cf-af2``'s default, so each means what it means on the
    reference backend. ``--defaults`` is never passed: it would move a multimer to 20 recycles, a
    0.5 angstrom early stop and 2,048 extra rows, where the reference recycles a fixed
    ``num_recycles``, never stops early and predicts at ColabDesign's depths. ``--tolerance`` is left
    out for the same reason, since its own default is that early stop off.

    ``--model`` is part of the server's signature, so each parameter set costs a restart and a weight
    load. The host ranks the folds; this returns them in the order it asked for.

    The alignments go in files rather than in the job: ``cf-af2`` refuses a job that carries its own,
    and reads none from it even when ``--a3m`` is given beside it.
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
