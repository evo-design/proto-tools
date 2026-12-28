# ESM3

## Toolkit Notes

These apply to every ESM3 tool in this toolkit (`esm3-embedding`, `esm3-sample`, `esm3-score`).

- **ESM3 is larger than many ESM-2 variants.** For sequence-embedding-only workloads, smaller ESM-2 variants are faster. Consider reaching for ESM3 when you want masked generative editing. This toolkit takes only amino-acid sequences as input and does not expose the structure or function tracks.
- **`batch_size` controls memory usage across the toolkit.** Lower it if you OOM. Raise it for short-sequence throughput. For `esm3-score`, `batch_size` counts masked variants pooled across all input sequences rather than sequences themselves (each input contributes one masked variant per position).

## Tools

### ESM3 Embeddings (`esm3-embedding`)

- **`repr_layer` selects which transformer layer is mean-pooled.** The default `-1` returns the post-norm output of the last block (matching ESM-2/ESMC `-1` semantics). Other indices select pre-norm per-block hidden states, captured via a forward hook because `ESM3.forward` discards them.
- **Per-position logits are large.** Enabling `return_logits` adds a per-position vocabulary-sized float tensor per sequence, dominating wall time and memory on long inputs. Leave it `False` unless the per-position distribution is needed.

### ESM3 Sampling (`esm3-sample`)

- **`iterative_refinement` produces more coherent joint samples than `single_pass`.** It runs ESM3's `batch_generate` over `num_steps` rounds (cosine or linear unmask schedule) instead of filling every mask independently in one pass. It is roughly `num_steps×` slower. Default to it when masking more than a handful of sites.
- **`masking_strategy` controls which positions get masked before sampling.** See the [masking strategy README](https://github.com/evo-design/proto-tools/blob/main/proto_tools/transforms/masking/README.md) for the available selection methods and tuning parameters. As an alternative to passing a strategy, pre-mask exact positions with `_` directly in the input string and the masking strategy is skipped entirely.
- **`temperature` scales the per-position logits before sampling.** Values of 0.5 to 0.7 yield conservative mutations close to the input. Values above 1.0 broaden exploration of the model's distribution.
- **`excluded_amino_acids` bans residues from masked positions.** Pass uppercase single-letter codes (e.g. `["C"]` to forbid new cysteines). Their logits are set to `-inf` before sampling, on both the `single_pass` and `iterative_refinement` paths. Unmasked residues are untouched, and returned logits stay unmasked so they still show what the model would have predicted.

### ESM3 Scoring (`esm3-score`)

- **Pseudo-perplexity is a relative score, not an absolute fitness.** It is measured against the model's training distribution and is sensitive to length, so it is most useful for comparing closely related sequences of similar length.
- **Ambiguous residues are excluded.** Perplexity is computed only over the 20 canonical amino acids. `X`, `B`, `Z`, and similar are dropped from both the log-likelihood sum and the position count.
