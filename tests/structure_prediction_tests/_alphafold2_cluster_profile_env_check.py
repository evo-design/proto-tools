"""Assert the AlphaFold2 worker builds cluster profiles when it folds with an alignment.

Runs inside the alphafold2 environment. AlphaFold2 assigns every extra alignment row to its
nearest sampled row and feeds each sampled row the averaged composition and deletion count of
its cluster; the call is unconditional inside the model upstream. ColabDesign leaves it off by
default for design work, and then fills those feature blocks with copies of the rows themselves,
which is an input the trained embedder never saw.

A flag alone proves nothing, so this folds the same alignment twice under one seed, once with
clustering on and once off, and requires the two structures to disagree.

The alignment has to be deeper than the sampled set for that to mean anything. ``make_msa_feats``
takes ``num_extra_msa = max(min(num - num_msa, num_extra_msa), 1)``, so an alignment no deeper than
``num_msa`` leaves the extra set empty and fully masked. Clustering an empty extra set returns each
row as its own profile, which is what the off path substitutes, so a shallow alignment folds
identically either way and proves nothing.
"""

from __future__ import annotations

from typing import Any

from inference import AlphaFold2Model  # standalone module; on PYTHONPATH inside the alphafold2 env

_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"
_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
_DEPTH = 1200  # over num_msa=512, so the extra set holds real rows for the clustering to summarize


def _homolog(index: int) -> str:
    """The query with three positions substituted, spread so the rows do not collapse together."""
    residues = list(_SEQUENCE)
    for offset in range(3):
        position = (index * 7 + offset * 11) % len(residues)
        residues[position] = _ALPHABET[(index + offset) % len(_ALPHABET)]
    return "".join(residues)


_A3M = f">query\n{_SEQUENCE}\n" + "".join(f">homolog_{i}\n{_homolog(i)}\n" for i in range(_DEPTH))

_PAYLOAD: dict[str, Any] = {
    "complex_data": {
        "complex_idx": 0,
        "chains": [_SEQUENCE],
        "chain_ids": ["A"],
        "seq_lengths": [len(_SEQUENCE)],
        "num_chains": 1,
        "total_residues": len(_SEQUENCE),
    },
    "num_recycles": 0,
    "active_models": [1],
    "seed": 1,
    "msa_a3m_content": _A3M,
    "device": "cuda",
    "verbose": False,
}


def main() -> None:
    worker = AlphaFold2Model()

    clustered = worker.predict(**_PAYLOAD)["candidates"][0]["pdb"]
    (model,) = [m for key, m in worker._models.items() if key[2]]
    assert model._args["use_cluster_profile"] is True, model._args["use_cluster_profile"]
    assert model._args["optimize_seq"] is False, "the gate drops the flag unless the sequence is data"

    # Rebuild the same model without clustering, so only that one argument differs.
    mk_af_model = worker._mk_af_model
    worker._mk_af_model = lambda **kwargs: mk_af_model(**{**kwargs, "use_cluster_profile": False})
    worker._models.clear()
    worker._model_defaults.clear()
    unclustered = worker.predict(**_PAYLOAD)["candidates"][0]["pdb"]

    assert clustered != unclustered, "clustering changed nothing, so the profile blocks are still copies"

    print("AF2_CLUSTER_PROFILE_OK")


if __name__ == "__main__":
    main()
