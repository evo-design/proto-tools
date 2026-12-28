"""Assert the AlphaFold2 worker folds every parameter set ``active_models`` names.

Runs inside the alphafold2 environment. ColabDesign's ``_get_model_nums`` truncates to
``opt["num_models"]``, which defaults to 1, so a worker that forgets to raise it returns one
candidate where two were asked for. Only the worker's own return shows that: the host keeps the
best-ranked fold, so two sets collapse to one structure whenever the first set ranks best.
"""

from __future__ import annotations

from inference import dispatch  # standalone module; on PYTHONPATH inside the alphafold2 env

_SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQ"


def _payload(active_models: list[int]) -> dict:
    return {
        "operation": "predict",
        "complex_data": {
            "complex_idx": 0,
            "chains": [_SEQUENCE],
            "chain_ids": ["A"],
            "seq_lengths": [len(_SEQUENCE)],
            "num_chains": 1,
            "total_residues": len(_SEQUENCE),
        },
        "num_recycles": 0,
        "active_models": active_models,
        "seed": 1,
        "device": "cuda",
        "verbose": False,
        "include_pae_matrix": False,
    }


def main() -> None:
    both = dispatch(_payload([1, 2]))["candidates"]
    assert len(both) == 2, f"asked for two parameter sets, got {len(both)} candidates"
    assert [candidate["model_num"] for candidate in both] == [1, 2], [c["model_num"] for c in both]

    first, second = both[0]["pdb"], both[1]["pdb"]
    assert first != second, "both candidates carry the same PDB, so one fold was duplicated"
    for candidate in both:
        records = candidate["pdb"].count("\nMODEL ") + candidate["pdb"].startswith("MODEL ")
        assert records == 1, f"set {candidate['model_num']} holds {records} MODEL records, expected 1"

    one = dispatch(_payload([1]))["candidates"]
    assert len(one) == 1, f"asked for one parameter set, got {len(one)} candidates"

    print("AF2_ACTIVE_MODELS_OK")


if __name__ == "__main__":
    main()
