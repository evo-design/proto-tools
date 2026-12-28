"""ESMFold2 on the colabfold backend: folds the host's job with ``cf-ef2``."""

import json
import sys
from typing import Any

from standalone_helpers import get_logger
from standalone_helpers.colabfold import fold, get_memory_stats, to_device

__all__ = ["dispatch", "get_memory_stats", "to_device"]

logger = get_logger(__name__)

# Biohub's two released checkpoints, under the names cf-ef2 knows them by.
MODELS = {"esmfold2": "ef2", "esmfold2-fast": "ef2-fast"}
# Biohub's own treatment of a drawn row's all-gap chain segments; cf-ef2 defaults to its improvement on it.
MSA_DRAW = "native"
# The reference folds without pair dropout, where the port defaults to 0.3 on a released checkpoint.
LM_DROPOUT = 0
# Biohub's checkpoint default, which the reference's fold leaves alone.
MSA_COLUMN_MASK_RATE = 0.1


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Fold one job on the resident ``cf-ef2`` server, with the host's ESMFold2 settings as flags.

    Every setting that moves the fold is passed, never left to ``cf-ef2``'s default, so each means
    what it means on the reference backend. Unlike Boltz-2's, this sampler needs no correcting: the
    port's own defaults already are Euler steps on the Karras schedule with churn, and its
    ``--inputs-window`` already is Biohub's 128, so no ``--update``, ``--schedule``, ``--no-churn``
    or ``--inputs-window`` is sent. ``--defaults`` is never sent either, since it would set the
    trunk's passes behind ``num_loops``'s back.

    The alignments go in files, one per protein chain in chain order: Metal's ``cf-ef2`` refuses a
    job carrying its own, so the file route is the one that serves both builds.
    """
    checkpoint = input_dict["model_checkpoint"]
    a3m: list[str] = input_dict["a3m"]
    flags = [
        f"--seed={input_dict['seed']}",
        # num_loops counts Biohub's refinement loops; the trunk makes one pass more than that.
        f"--passes={input_dict['num_loops'] + 1}",
        f"--steps={input_dict['num_sampling_steps']}",
        f"--samples={input_dict['diffusion_samples']}",
        f"--msa-draw={MSA_DRAW}",
        f"--lm-dropout={LM_DROPOUT}",
    ]
    # Both are refused unless the checkpoint has an MSA encoder, which only the larger one does.
    if checkpoint == "esmfold2" and a3m:
        flags.append(f"--msa-max-depth={input_dict['msa_max_depth']}")
        flags.append(f"--msa-column-mask-rate={MSA_COLUMN_MASK_RATE}")
    samples: list[dict[str, Any]] = fold(
        input_dict["job"],
        toolkit="esmfold2",
        binary="cf-ef2",
        model=MODELS[checkpoint],
        device=input_dict["device"],
        flags=flags,
        # cf-ef2 has no mmCIF writer on Apple silicon, so both builds write the one format.
        suffix=".pdb",
        input_files={"a3m": a3m},
    )
    return {"samples": samples}


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        result = dispatch(json.load(f))
    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
