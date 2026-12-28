# Malinois

## Toolkit Notes

These apply to every Malinois tool in this toolkit (`malinois-score`, `malinois-gradient`).

- **Requires a GPU.** Both tools load a PyTorch Malinois checkpoint and run most practically on CUDA.
- **Weights are provisioned automatically.** By default, the standalone worker downloads the published CODA artifact into the managed model cache and verifies its MD5 checksum. It tries the Tewhey Lab's public bucket first and the Zenodo record second; both are upstream sources recorded in `links.yaml`, and the one MD5 pin covers either, so a host that is refusing requests does not block the download.
- **The gradient tool is a single evaluation.** It returns each requested cell's raw activity and optional gradient for the provided logits; run it from an optimizer for iterative design.

## Tools

### Malinois Score (`malinois-score`)

- **Sequence length is fixed by default.** Inputs must match `seq_length`, which defaults to 200 bp.
- **Cell type keys are canonical.** Request outputs as `K562`, `HepG2`, and `SKNSH`; `SKNSH` maps to the SK-N-SH model output.
- **Batch size affects throughput.** Increase `batch_size` for many same-length inserts when GPU memory allows.

### Malinois Gradient (`malinois-gradient`)

- **Logits are batched.** Pass logits with shape `B x L x 4` in `A,C,G,T` order; use `B=1` for a single candidate. Every batch item must share one sequence length.
- **`temperature`** controls how the input logits are converted into nucleotide probabilities using `softmax(logits / temperature)`. Lower temperatures make the distribution more concentrated around the most likely nucleotide at each position, while higher temperatures produce more uniform distributions. The default is `1.0`, and the returned gradient is calculated with respect to the input logits. `soft` and `hard` then control how that relaxed state reaches the model.
- **Advanced option:** `temperature=None` skips softmax and treats the input as probabilities rather than logits. Most users should leave the default in place. In this case, each row must contain nonnegative values that sum to 1, and the returned gradient is calculated with respect to those probabilities. This is generally less convenient for gradient-based optimization because updating probabilities directly can cause them to become negative or no longer sum to 1. Optimizing logits avoids this issue, since softmax always produces a valid probability distribution. However, working directly with probabilities can be useful when using an optimizer designed for probability distributions or when exact zero probabilities are needed to exclude particular tokens.
- **The value is the raw activity, not a bounded transform of it.** Each term reports the model's own activity score, and the gradient beside it is that score's derivative. The saturating objective this tool used to compute internally is now a goal: `SigmoidGoal(direction="maximize", center=4.0, scale=1.0)` reproduces the former `direction="max"` with the former default centre and scale, and `direction="minimize"` the former `"min"`. A weight on the goal balances cells against each other.
- **All three cells share one forward pass.** Each requested cell gets its own backward over that shared graph, so asking for K cells costs one forward and K backwards rather than K of each.
- **`soft` and `hard` control the relaxation.** The default (`soft=1.0`, `hard=0.0`) feeds pure softmax probabilities. Set `hard=1.0` for a straight-through estimator. The forward pass sees a hard one-hot while gradients still flow through the probabilities. Lowering `soft` blends the raw input matrix in, which is differentiable but outside the model's training distribution.
