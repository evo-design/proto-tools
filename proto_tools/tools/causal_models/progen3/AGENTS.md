# ProGen3

## Toolkit Notes

These apply to every ProGen3 tool in this toolkit (`progen3-sample`, `progen3-score`).

- **Requires a GPU. Memory scales with checkpoint size.** This toolkit exposes the `progen3-112m` through `progen3-3b` checkpoints. Larger checkpoints are more capable but need substantially more GPU memory. `device="cpu"` is rejected: the model code places tensors with `torch.cuda`.
- **`batch_size` trades memory for throughput across both tools.** It sets how many same-length prompts (`progen3-sample`) or sequences (`progen3-score`) are processed per GPU forward pass. Raise it for higher throughput on many short sequences. Lower it (default `8`) if generation or scoring runs out of GPU memory.
- **`model_checkpoint` selects the model size.** The default is `progen3-762m`. Smaller checkpoints (`progen3-112m`, `progen3-219m`, `progen3-339m`) are faster and lighter, while `progen3-1b` and `progen3-3b` are more capable at higher memory cost.

## Tools

### ProGen3 Sampling (`progen3-sample`)

- **`direction` chooses which terminus is generated.** `"forward"` (the default) continues a prompt from the N-terminus toward the C-terminus. `"reverse"` treats the prompt as a C-terminal fragment and generates toward the N-terminus. Note that the reverse generation will append to the prompt to grow the sequence on the left. All starting sequences should still be provided in the left to right direction from N->C.
- **Sampling defaults are conservative.** `temperature` defaults to `0.2` and `top_p` to `0.95`, which keep generations close to natural-looking sequences. Raise `temperature` for more diverse but riskier designs. This tool exposes only nucleus (`top_p`) sampling for ProGen3. There is no top-k cutoff.
- **`max_new_tokens` and `min_new_tokens` bound the generated length.** They count only newly generated residues (default `256` and `1`), separate from the prompt length.
- **Output includes the prompt by default.** `prepend_prompt=True` (the toolkit default) returns the prompt joined to its continuation. Set it `False` to receive only the newly generated residues.
- **Generated sequences are candidates.** Validate them with downstream tools (for example structure prediction, function annotation, or homology search) before drawing biological conclusions.

### ProGen3 Scoring (`progen3-score`)

- **Scores are bidirectional, not a single-direction log-likelihood.** The reported `log_likelihood`, `avg_log_likelihood`, and `perplexity` average the forward and reverse passes and include the direction and end tokens, as upstream does, so they are not directly comparable to a one-directional model's scores. The per-position values cover residues only, so their mean differs slightly from `avg_log_likelihood`.
- **Compare length-normalized scores within one checkpoint.** Total `log_likelihood` scales with sequence length, so use `perplexity` or `avg_log_likelihood` when comparing sequences of different lengths. Different checkpoints learn different distributions that are not calibrated to a common scale, so scores from different `model_checkpoint` values are hard to compare directly. A lower perplexity means the sequence is more consistent with that checkpoint's training distribution.
- **`return_logits` defaults to `False`.** Leave it off unless you need the per-position distributions, since the logits tensor is large (sequence length by the token vocabulary).
