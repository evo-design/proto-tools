# AbLang

## Toolkit Notes

These apply to every AbLang tool in this toolkit (`ablang-embedding`, `ablang-gradient`, `ablang-sample`, `ablang-score`).

- **All four tools route automatically among the three AbLang checkpoints based on the chains provided.** Providing only a heavy chain selects `ablang1-heavy`, providing only a light chain selects `ablang1-light`, and providing both selects the paired `ablang2-paired` checkpoint. At least one chain must be set on each input.
- **Every antibody in a batched embedding, scoring, or sampling call must use the same chain configuration.** Those three tools accept a list of antibodies in a single call, and every antibody in that list must provide the same combination of heavy and light chains so that all entries route to the same checkpoint. Mixed lists are rejected with a clear error.
- **AbLang is appropriate for antibody variable-domain sequences only.** Non-antibody proteins should be analysed with a general-purpose protein language model such as ESM2 rather than AbLang, which was trained exclusively on antibody sequences and produces unreliable scores or embeddings outside that distribution.

## Tools

### AbLang Embeddings (`ablang-embedding`)

- **Provide both chains when available to get the paired representation.** Setting both `heavy_chain` and `light_chain` on the `Antibody` input routes to `ablang2-paired`, which captures inter-chain co-evolutionary signals that the single-chain checkpoints cannot. Provide only one chain to use the corresponding single-chain model.
- **Use the returned attention mask when pooling or comparing positions.** Variable-length sequences in a batch are padded to the longest input, and the attention mask flags which positions are real (1) versus padding (0). Downstream per-position analyses should respect the mask.

### AbLang Sampling (`ablang-sample`)

- **Use the underscore (`_`) as the mask character.** Other placeholders such as `*`, `X`, or `<mask>` are not recognised. Each underscore in the input sequence is replaced with a sample drawn from the model distribution at that position.
- **`temperature` controls the sampling stochasticity.** The default of `1.0` samples from the unscaled model distribution, producing different sequences across repeated calls. Set `temperature=0` for greedy argmax decoding, which matches AbLang's native `restore` mode and produces deterministic output. Lower positive values sharpen toward the top prediction, higher values flatten toward uniform. Use `seed` to make stochastic runs reproducible.
- **`align=True` requires paired antibodies.** AbLang builds its ANARCI spread from a heavy/light pair, so a heavy-only or light-only request is rejected up front rather than failing inside the library.
- **Set `align=True` to extend unknown-length termini.** When the input sequence is shorter than expected, enabling ANARCI-based alignment lets AbLang restore residues at the N or C terminus as well as in the middle of the sequence. Setting `align=True` forces greedy decoding regardless of the `temperature` setting, since the ANARCI alignment is incompatible with stochastic sampling.
- **`excluded_amino_acids` bans residues from masked positions.** Pass uppercase single-letter codes (e.g. `["C"]` to forbid new cysteines). It applies on every fill path, including greedy `restore` decoding at `temperature=0` and the `align=True` spread.
- **Set `return_logits=True` to recover the per-position amino-acid distribution.** When enabled, the output carries a per-position logit matrix of shape `(num_sequences, seq_len, 20)` alongside the sampled sequence, which is useful for downstream re-ranking or post-hoc analysis. The default omits the logits to keep the response small.

### AbLang Scoring (`ablang-score`)

- **Pseudo-log-likelihood scores from different checkpoints sit on different scales and are not directly comparable.** Each of `ablang1-heavy`, `ablang1-light`, and `ablang2-paired` was trained independently and produces scores on its own scale, so heavy-chain scores cannot be compared against light-chain scores and single-chain scores cannot be compared against paired-chain scores. Only compare antibodies that were scored with the same model variant.
- **Higher pseudo-log-likelihood corresponds to a more probable sequence under AbLang.** Use scores comparatively across variants of the same antibody rather than as an absolute developability or affinity score. A high score reflects sequence likeness to the training distribution, not predicted experimental performance.

### AbLang Gradient (`ablang-gradient`)

- **Input logits use the canonical protein order `ACDEFGHIKLMNPQRSTVWY`.** The tool implementation internally maps to AbLang's vocabulary order before the forward pass and returns the gradient in the same canonical order, so the user does not need to handle the AbLang-specific token order separately.
- **`temperature`** controls how the input logits are converted into amino acid probabilities using `softmax(logits / temperature)`. Lower temperatures make the distribution more concentrated around the most likely amino acid at each position, while higher temperatures produce more uniform distributions. The default is `1.0`, and the returned gradient is calculated with respect to the input logits. Both chains share one `temperature`.
- **Advanced option:** `temperature=None` skips softmax and treats the input as probabilities rather than logits. Most users should leave the default in place. In this case, each row must contain nonnegative values that sum to 1, and the returned gradient is calculated with respect to those probabilities. This is generally less convenient for gradient-based optimization because updating probabilities directly can cause them to become negative or no longer sum to 1. Optimizing logits avoids this issue, since softmax always produces a valid probability distribution. However, working directly with probabilities can be useful when using an optimizer designed for probability distributions or when exact zero probabilities are needed to exclude particular tokens.
- **`soft` and `hard` control the relaxation.** The default (`soft=1.0`, `hard=0.0`) feeds pure softmax probabilities. Set `hard=1.0` for a straight-through estimator. The forward pass sees a hard one-hot while gradients still flow through the probabilities. Lowering `soft` blends the raw input matrix in, which is differentiable but outside the model's training distribution.
- **Set `compute_gradient=False` for forward-only scoring.** This skips the backward pass, so the term's `gradient` is `None` while its `term_value` is still returned, which is useful for ranking candidates from a Monte Carlo proposal without paying the backward-pass cost.
