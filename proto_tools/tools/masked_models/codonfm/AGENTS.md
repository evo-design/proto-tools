# CodonFM (Encodon)

## Toolkit Notes

These apply to every CodonFM tool in this toolkit (`codonfm-fitness`, `codonfm-score`, `codonfm-embedding`, `codonfm-gradient`, `codonfm-sample`).

- **Checkpoints download on demand.** The `nvidia/NV-CodonFM-Encodon-*-v1` repos are public. The standalone worker fetches the `.safetensors` weights and their `config.json` on first use and caches them. No HuggingFace token is required (one is used automatically if present).
- **A CUDA GPU is required.** The pinned upstream Encodon attention implementation uses xFormers kernels that do not provide a CPU execution path.
- **Inputs are codon-aligned nucleotide sequences.** Each length must be a multiple of 3. RNA `U` is mapped to `T`, while ambiguous bases such as `N` are rejected because upstream tokenization would shift codon positions. Inputs are not checked for a start codon, terminal stop, internal stops, or coding-strand orientation.
- **Max sequence length is 6138 nt (2046 codons).** Encodon's positional cap is 2048 tokens. Longer inputs raise `ValueError` rather than truncating.
- **The default checkpoint is `encodon_80m`.** It is the fastest. The 600M/1B checkpoints trade throughput for fidelity. Pick a larger one for final scoring.

## Tools

### CodonFM Fitness (`codonfm-fitness`)

- **Fitness is a relative score against Encodon's training distribution, not an absolute quantity.** It is most meaningful when comparing related sequences of similar length. The per-token mean already normalizes for length, but very short sequences are noisy.
- **`batch_size` trades memory for throughput.** Lower it if you OOM on long CDS, raise it for short sequences.

### CodonFM Score (`codonfm-score`)

- **Each mutation carries its own reference sequence, codon position (1-based), and ref/alt codons.** The reference codon is validated against the sequence at that position, so an off-by-one frame error is caught before dispatch rather than silently mis-scored.
- **Scores are position-conditional.** The same substitution scored in different sequence contexts will differ. That context-dependence is the point.

### CodonFM Embeddings (`codonfm-embedding`)

- **Different checkpoints produce different embedding sizes.** Representations from one checkpoint do not transfer to another without re-fitting downstream models. Pick one and keep it fixed for an analysis.

### CodonFM Gradient (`codonfm-gradient`)

- **`temperature`** controls how the input logits are converted into codon probabilities using `softmax(logits / temperature)`. Lower temperatures make the distribution more concentrated around the most likely codon at each position, while higher temperatures produce more uniform distributions. The default is `1.0`, and the returned gradient is calculated with respect to the input logits.
- **Advanced option:** `temperature=None` skips softmax and treats the input as probabilities rather than logits. Most users should leave the default in place. In this case, each row must contain nonnegative values that sum to 1, and the returned gradient is calculated with respect to those probabilities. This is generally less convenient for gradient-based optimization because updating probabilities directly can cause them to become negative or no longer sum to 1. Optimizing logits avoids this issue, since softmax always produces a valid probability distribution. However, working directly with probabilities can be useful when using an optimizer designed for probability distributions or when exact zero probabilities are needed to exclude particular tokens.
- **`soft` and `hard` control the relaxation.** The default (`soft=1.0`, `hard=0.0`) feeds pure softmax probabilities. Set `hard=1.0` for a straight-through estimator. The forward pass sees a hard one-hot while gradients still flow through the probabilities. Lowering `soft` blends the raw input matrix in, which is differentiable but outside the model's training distribution.
- **`compute_gradient=False` runs forward-only.** The term's `gradient` is `None` but its `term_value` and the item `metrics` are still populated. This is a masked pseudo-log-likelihood objective. It is distinct from the visible-token objective returned by `codonfm-fitness`.

### CodonFM Sampling (`codonfm-sample`)

- **`num_mutations` and `mask_fraction` are mutually exclusive.** `num_mutations` sets an exact number of positions to resample, not a guaranteed Hamming distance: the model can draw the original codon again.
- **`temperature` controls diversity.** Below 1.0 sharpens toward the model's favorite codon. Above 1.0 broadens exploration. Because sampling is stochastic, pass a `seed` for reproducible proposals.
- **`excluded_amino_acids` bans residues from resampled codons.** Pass uppercase single-letter codes (e.g. `["C"]` to forbid new cysteines). Every codon encoding one of them is dropped from the draw, so the constraint is on the translated residue rather than on any specific codon. Codons outside the resampled positions are untouched, so an excluded residue already present in the input survives unless its codon is masked.
