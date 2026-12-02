"""tests/causal_models_tests/_progen3_upstream_score_env_check.py.

Runs inside the progen3 env through ``run_in_env``. For each sequence argument it scores the sequence
with the worker's ``ProGen3Model.score`` and with upstream ``ProGen3Scorer.score_batch`` (one sequence
per call on both sides, so padding is identical), and recomputes every residue's forward and reverse
log-likelihood from the two passes' logits independently of the worker's per-position bookkeeping.
Prints ``PROGEN3_UPSTREAM_SCORE_OK`` when the aggregate matches upstream and each residue's values are
its own.
"""

import os
import sys

import inference
import torch
from progen3.scorer import ProGen3Scorer

checkpoint, sequences = sys.argv[1], sys.argv[2:]
device = os.environ["RUN_IN_ENV_DEVICE"]
model = inference.ProGen3Model(model_checkpoint=checkpoint)
model.load(device)
upstream = ProGen3Scorer(model.model)
preparer = upstream.batch_preparer

for index, sequence in enumerate(sequences):
    ours = model.score([sequence], device=device)
    expected = upstream.score_batch([sequence])["log_likelihood"][0]
    got = ours["metrics"][0]["avg_log_likelihood"]
    assert abs(got - expected) < 1e-3, f"seq{index}: avg_log_likelihood {got} != upstream {expected}"

    per_position = ours["per_position_metrics"][0]
    for reverse, key in ((False, "forward_log_likelihood"), (True, "reverse_log_likelihood")):
        kwargs = preparer.get_batch_kwargs([sequence], device=torch.device(device), reverse=reverse)
        with torch.no_grad():
            logits = (
                model.model(
                    input_ids=kwargs["input_ids"],
                    sequence_ids=kwargs["sequence_ids"],
                    position_ids=kwargs["position_ids"],
                    return_dict=True,
                )
                .logits[0]
                .float()
            )
        log_probs = torch.log_softmax(logits, dim=-1)
        ids = kwargs["input_ids"][0]
        # Residue tokens sit at 2..L+1 in reading order; row t - 1 predicts token t.
        residue_ll = [log_probs[t - 1, ids[t]].item() for t in range(2, len(sequence) + 2)]
        if reverse:
            residue_ll.reverse()
        values = per_position[key]
        assert len(values) == len(sequence), f"seq{index} {key}: {len(values)} values for {len(sequence)} residues"
        worst = max(abs(a - b) for a, b in zip(values, residue_ll, strict=True))
        assert worst < 1e-3, f"seq{index} {key}: off by up to {worst} from each residue's own log-likelihood"
    print(f"seq{index} avg_log_likelihood={got:.5f} upstream={expected:.5f}")

print("PROGEN3_UPSTREAM_SCORE_OK")
