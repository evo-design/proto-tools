"""Assert the AlphaFold2 worker masks its MSA at inference, and only when predicting.

Runs inside the alphafold2 environment. Stock AlphaFold2 applies ``make_masked_msa`` under its
eval config, so prediction must too; ColabDesign leaves it off by default for design work, and the
four gradient protocols keep it off, since corrupting the MSA from a drawn key inside a gradient
loop would be wrong.

What proves masking is on is a fold, not a flag: with masking off and no alignment, the model has
nothing left to draw, so two seeds give the same structure. Two seeds that disagree can only be the
mask positions moving.
"""

from __future__ import annotations

from inference import AlphaFold2Model  # standalone module; on PYTHONPATH inside the alphafold2 env

_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"


def _payload(seed: int) -> dict:
    return {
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
        "seed": seed,
        "device": "cuda",
        "verbose": False,
    }


def main() -> None:
    worker = AlphaFold2Model()

    first = worker.predict(**_payload(1))["candidates"][0]["pdb"]
    second = worker.predict(**_payload(2))["candidates"][0]["pdb"]
    assert first != second, "two seeds folded one unaligned sequence identically, so nothing is masked"

    (prediction,) = [model for key, model in worker._models.items() if key[4]]
    assert prediction._args["use_mlm"] is True, prediction._args["use_mlm"]
    assert prediction.opt["mlm"]["replace_fraction"] == 0.15, prediction.opt["mlm"]

    gradient = worker._get_model(protocol="hallucination", use_multimer=False, use_msa=False, use_mlm=False)
    assert gradient._args["use_mlm"] is False, gradient._args["use_mlm"]
    assert gradient is not prediction, "the gradient protocol reused the prediction model, masking and all"

    print("AF2_MSA_MASKING_OK")


if __name__ == "__main__":
    main()
