# ESM C (Cambrian)

## Toolkit Notes

These apply to every ESM C tool in this toolkit (`esmc-embedding`, `esmc-gradient`, `esmc-sae-features`).

- **ESM C shares the Biohub `esm` environment with ESM3.** Both are distributed in the same `esm` package and use a single shared on-disk environment (`biohub_esm`). Installing either tool installs the environment for both.
- **All checkpoints are MIT-licensed and ungated.** `esmc_300m`, `esmc_600m`, and `esmc_6b` are all free for academic and commercial use, and none require a HuggingFace token. Weights download automatically on first use. `esmc_6b` downloads roughly 25 GB.
- **Both tools read the same backbone weights.** `esmc-embedding` and `esmc-sae-features` load `biohub/ESMC-300M` and its siblings (1.3 GB for 300M, 2.3 GB for 600M, 25.4 GB for 6B), so the backbone downloads once. `esmc-embedding` goes through the legacy `ESMC` wrapper. `esmc-sae-features` loads it as `EsmcModel`, which is what the SAEs are published and documented against. Reading activations through the `ESMC` wrapper instead agrees on only about 99% of active features, which is the wrong trade for an interpretability tool. Each backbone is loaded only when its tool is first called.
- **`batch_size` controls memory usage.** Lower it if you run out of GPU memory. Raise it to process short sequences faster. For repeated single-batch calls, use `ToolInstance.persist_tool("esmc")` to keep the model loaded in memory between calls. For multi-GPU or large-batch runs, prefer `ToolPool`.

## Tools

### ESM C Embeddings (`esmc-embedding`)

- **`model_checkpoint` selects the model size.** `esmc_300m` (the default) has embedding size 960, `esmc_600m` has 1152, and `esmc_6b` has 2560. Larger checkpoints give richer representations but cost more GPU memory and time. `esmc_6b` loads about 13 GB of bf16 weights, before activations that grow with sequence length and `batch_size`.
- **`repr_layer` selects which internal model layer the embedding is taken from.** The default `-1` uses the final layer. Other values select earlier layers.
- **Per-position scores are large.** Enabling `return_logits` adds an array of size (sequence length by 20) per sequence, which dominates runtime and memory for long inputs. Leave it set to `False` unless you need the per-position scores.

### ESM C Gradient (`esmc-gradient`)

- **`temperature` chooses the gradient space.** The default `1.0` reads the input as unnormalized logits and applies `softmax(logits / T)`, returning logit-space gradients. `None` reads the input as a probability distribution and returns probability-space gradients. Use it only with a method that keeps rows on the simplex.
- **`soft` and `hard` control the relaxation.** `soft=1.0, hard=0.0` (the default) feeds pure softmax probabilities. Raising `hard` toward 1 forwards a one-hot while keeping a differentiable backward path (a straight-through estimator), which matters when the model should see discrete residues.
- **`batch_size` trades memory for speed.** It sets how many masked positions share a forward pass. Lower it if a long sequence runs out of GPU memory, raise it for throughput.
- **One call can score many candidates.** Pass a list to `inputs` and the batch is distributed across available devices, returning one result per candidate in input order.

### ESM C SAE Features (`esmc-sae-features`)

- **`layers` selects which activations are decomposed.** The default is the ~75%-depth layer Biohub sweeps (300M: 23, 600M: 27, 6B: 60), where representations transfer best to downstream tasks. Each extra layer adds a download and GPU memory.
- **`sae_target` picks what the SAE reads.** `hidden_states` (the default) decomposes the accumulated residual stream after a block, so features reflect everything the model has built up to that depth; it is what the ESM Atlas and the published feature descriptions use. `mlp_outputs` decomposes only that block's own MLP contribution before the residual add, which attributes a feature to one layer's computation. MLP-output SAEs are published only at `codebook_size=131072`.
- **`k` and `codebook_size` are only free at the sweep layer.** All-layer SAEs exist at `k=64` and one codebook size, so varying either requires `layers` to be exactly the sweep layer. The config rejects unpublished combinations and names the valid alternatives.
- **Only requested layers are downloaded, and layer size tracks `codebook_size`.** Each layer file holds an encoder and decoder of `d_model x codebook_size` weights, so a hidden-state layer is 0.13 GB on 300M and 0.34 GB on 6B, while an MLP-output layer (131072 codebook) is 1.0 GB and 2.7 GB respectively. Requesting every layer of the 6B MLP collection would pull roughly 217 GB. The tool logs a warning past 10 GB rather than refusing, since a deliberate multi-layer sweep is legitimate.
- **Rank features by normalized activation, not raw magnitude.** The largest raw activations belong to features that fire on nearly every protein and say little. Biohub's published statistics correct for this: `(activation / uniref90_max_activation) * uniref90_idf` scales a feature to [0, 1] and upweights rare ones. `describe_sae_features` in `helpers.py` returns both statistics alongside each feature's label, for the one SAE with published descriptions (`ESMC-6B-sae-layer60-k64-codebook16384`, which the 6B defaults resolve to).
- **Output size scales with `k` times sequence length.** Each residue carries `k` indices and `k` magnitudes, so a 300-residue protein at `k=64` yields 19,200 pairs per layer.
