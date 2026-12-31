# ESM-IF1

## Toolkit Notes

These apply to every ESM-IF1 tool in this toolkit (`esm-if1-sample`, `esm-if1-score`).

- **Residues ESM-IF1's parser cannot read are designed around, not refused.** Its parser keeps a residue only when biotite maps the residue name to one letter and the residue carries at least one atom named `N`, `CA`, `C` or `O`. GFP's CRO chromophore fails both. The design comes back covering the whole chain with those residues at their input identity, and `chains[].modifications` records them.
- **`fixed_positions` is renumbered into the model's own numbering for you.** ESM-IF1 addresses a residue by its ordinal among the residues it read, which diverges from the chain's numbering after the first residue it skips. Give positions in the structure's numbering, counted from 1. A position naming a residue the parser cannot read is dropped with a warning, since the model never redesigns it anyway.
- **`esm-if1-score` takes only the residues the parser reads.** Its `sequence` must be that shorter sequence, not the whole chain. The error names the expected length and both gates.

- **Requires a GPU.** The geometric encoder and autoregressive decoder are not practical on CPU. Model weights download automatically on first use through the `fair-esm` package.
- **ProteinDPO is the default for both tools.** `esm-if1-sample` and `esm-if1-score` both default `weights_variant` to `protein_dpo`, the stability-aligned variant, so by default designs are biased toward stability and scores reflect predicted stability rather than the original ESM-IF1 likelihood. Set `weights_variant` to `esmif` for the original ESM-IF1 model in either tool.

## Tools

### ESM-IF1 Sampling (`esm-if1-sample`)

- **`temperature` defaults to `1.0`, rather than the `0.1` used by the other inverse-folding tools.** ESM-IF1's reference inference samples at `1.0`, and this toolkit retains that default, so its designs are more diverse than those produced by the backbone-MPNN models. Lower it toward `0.1` for conservative, near-greedy designs, and raise it for greater variation.
- **`batch_size` controls how many sequences are produced per worker dispatch.** It defaults to `num_sequences_per_structure`, so the whole request is handled in one dispatch. The model still decodes the sequences one at a time. Lower it to bound peak GPU memory when a large request or long backbone exhausts memory.
- **Non-redesigned chains still shape the design.** Chains you do not select stay as fixed structural context rather than being ignored, so designing one chain of a complex accounts for its partners. `fixed_positions` is counted from 1, not 0 to follow biological conventions for residue selection.
- **Output is structured per design.** `output.design_sets[i].complexes[j]` is an `ESMIF1Design`. The designed target sequence is `design.designed_chains[0].sequence` and the log-likelihood is `design.metrics["log_likelihood"]`. `ESMIF1Design` is a `Complex` subclass and can be passed directly to structure predictors.

### ESM-IF1 Scoring (`esm-if1-score`)

- **Lower perplexity is better, and it tracks the log-likelihood directly.** Perplexity is `exp(-avg_log_likelihood)`, so the two metrics rank candidates identically. Treat the score as compatibility under the model, not a guarantee the sequence folds, and confirm shortlisted candidates with a structure predictor.
