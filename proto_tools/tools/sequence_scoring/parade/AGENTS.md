# PARADE

## Toolkit Notes

These apply to every PARADE tool in this toolkit (`parade-activity`, `parade-stability`, `parade-gradient`, `parade-stability-gradient`).

- **Runs on GPU or CPU.** The tools load a small PyTorch LegNet checkpoint; a GPU speeds up large batches but is not required.
- **Weights are provisioned automatically.** `model_checkpoint="parade"` (the default) uses the checkpoints published with the paper, which environment setup downloads from the pinned `autosome-ru/parade` commit into the managed model cache and checks against their SHA-256. Set `model_checkpoint` to your own `.ckpt` path or `https` link to use a different checkpoint.
- **Predictions are faithful to the reference.** The vendored PARADE model/data modules are the verbatim upstream bodies (with only a provenance/Ruff header added per file), so the published checkpoints load and score exactly as they do upstream.

## Tools

### PARADE UTR Activity (`parade-activity`)

- **Pick the construct type.** Set `construct_type` to `utr5` or `utr3`. It selects the matching checkpoint and cell-code panel.
- **Cell codes are panel-specific.** `c13` exists only for `utr3`. Select a cell line by either its code (`c2`) or its cell-line name (`HepG2`, case-insensitive). Leave `cell_types` empty to return the full panel for the construct type.
- **Match the training length.** Upstream trained the 5' UTR model on ~50-nt inserts and the 3' UTR model on ~240-nt (roughly 200–300 nt) inserts; the model accepts any length (adaptive pooling) but predictions are only meaningful near the training regime.
- **Mixed lengths batch together.** Different-length sequences in one call are batched per length group. RNA input (`U`) is accepted and mapped to `T`.

### PARADE mRNA Stability (`parade-stability`)

- **Stability has no cell conditioning.** The model returns a single log-ratio per sequence.
- **Use the training length.** Upstream trained this stability model on 186-nt sequences (its `seqsize`); score near that length. Mixed lengths in one call are batched per length group.
- **Higher is more stable.** The `log_ratio` output is directly comparable across candidates.

### PARADE UTR Activity Gradient (`parade-gradient`)

- **Logits are batched.** Pass logits with shape `B x L x 4` in `A,C,G,T` order; use `B=1` for a single candidate. Every batch item must share one sequence length.
- **`temperature`** controls how the input logits are converted into nucleotide probabilities using `softmax(logits / temperature)`. Lower temperatures make the distribution more concentrated around the most likely nucleotide at each position, while higher temperatures produce more uniform distributions. The default is `1.0`, and the returned gradient is calculated with respect to the input logits. `soft` and `hard` then control how that relaxed state reaches the model.
- **Advanced option:** `temperature=None` skips softmax and treats the input as probabilities rather than logits. Most users should leave the default in place. In this case, each row must contain nonnegative values that sum to 1, and the returned gradient is calculated with respect to those probabilities. This is generally less convenient for gradient-based optimization because updating probabilities directly can cause them to become negative or no longer sum to 1. Optimizing logits avoids this issue, since softmax always produces a valid probability distribution. However, working directly with probabilities can be useful when using an optimizer designed for probability distributions or when exact zero probabilities are needed to exclude particular tokens.
- **Terms target cell codes.** Each term in `gradient_terms` names a `cell_type`, its code (`c2`) or cell-line name (`HepG2`, case-insensitive), which must be in the `construct_type` panel. A bare code or name is accepted as shorthand, and a cell may be named only once.
- **`soft` and `hard` control the relaxation.** The default (`soft=1.0`, `hard=0.0`) feeds pure softmax probabilities. Set `hard=1.0` for a straight-through estimator. The forward pass sees a hard one-hot while gradients still flow through the probabilities. Lowering `soft` blends the raw input matrix in, which is differentiable but outside the model's training distribution.

### PARADE Stability Gradient (`parade-stability-gradient`)

- **Direction is a goal, not a setting.** The tool reports the predicted `log_ratio` as it is, in one term per candidate; `MaximizeGoal()` drives the sequence toward higher predicted stability and `MinimizeGoal()` does the reverse. Maximizing is the advised direction, so composing without naming a goal already steps toward stability.
- **The quantity is a single scalar, so there are no per-cell terms.** Where `parade-gradient` takes one term per cell line, stability has just the one.
- **It runs the stability checkpoint**, which is a different model from the activity checkpoints. There is no `construct_type` here, since stability is not conditioned on a UTR construct.
- **One batch, one length.** The backend evaluates the batch in a single vectorized pass, so every candidate in a call must share a sequence length; the gradient comes back stacked and is split into one result per candidate.
