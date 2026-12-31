# ProGen2

## Toolkit Notes

These apply to every ProGen2 tool in this toolkit (`progen2-sample`, `progen2-score`).

- **Requires a GPU. Memory scales with checkpoint size.** The larger checkpoints, up to `progen2-xlarge` at 6.4 billion parameters, need substantially more GPU memory than `progen2-small`. CPU execution is not practical.
- **`batch_size` trades memory for throughput across both tools.** It sets how many prompts (`progen2-sample`) or sequences (`progen2-score`) are processed per GPU forward pass. Raise it for higher throughput on many short sequences. Lower it (default `8`) if generation or scoring runs out of GPU memory.
- **`model_checkpoint` selects the training distribution.** The default `progen2-large` and the `small`, `medium`, `base`, and `xlarge` checkpoints are trained on broad natural-protein collections (UniRef90 and BFD). `progen2-BFD90` is trained on the BFD90 set and `progen2-oas` on antibody sequences from the Observed Antibody Space. The choice of model has performance implications for both sampling and scoring.

## Tools

### ProGen2 Sampling (`progen2-sample`)

- **Generated output is trimmed by default.** Generated sequences are cut at the first stop token with the start/stop sentinels removed (`truncate_at_stop` and `strip_special_tokens`, both `True`). Set them `False` to keep the raw model output.
- **Sampling defaults are conservative.** `temperature` defaults to `0.2` and `top_p` to `0.95`, which keep generations close to natural-looking sequences. Raise `temperature` for more diverse but riskier designs. `top_k` defaults to `0`, which disables top-k truncation so only nucleus (`top_p`) sampling is applied.
- **`max_new_tokens` bounds the generated length.** It caps newly generated residues (default `256`), separate from the prompt length.
- **Output includes the prompt by default.** `prepend_prompt=True` (the toolkit default) returns the prompt joined to its continuation. Set it `False` to receive only the newly generated residues.
- **Generated sequences are candidates.** Validate them with downstream tools (for example structure prediction, function annotation, or homology search) before drawing biological conclusions.

### ProGen2 Scoring (`progen2-score`)

- **Compare length-normalized scores within one checkpoint.** Total `log_likelihood` scales with sequence length, so use `perplexity` or `avg_log_likelihood` when comparing sequences of different lengths. Different checkpoints learn different distributions that are not calibrated to a common scale, so scores from different `model_checkpoint` values are hard to compare directly. A lower perplexity means the sequence is more consistent with that checkpoint's training distribution.
- **`return_logits` defaults to `False`.** Leave it off unless you need the per-position distributions, since the logits tensor is large (sequence length by the token vocabulary).
- **A domain-matched checkpoint is not automatically better for scoring.** The ProGen2 paper found the antibody-specific `progen2-oas` checkpoint underperformed the universal checkpoints on antibody fitness prediction, so a universal checkpoint (such as the default `progen2-large`) is often the safer choice for scoring.
