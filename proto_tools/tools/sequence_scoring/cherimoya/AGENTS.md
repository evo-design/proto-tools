# Cherimoya

## Toolkit Notes

These apply to every Cherimoya tool in this toolkit (`cherimoya-catalog`, `cherimoya-score`, `cherimoya-predict`, `cherimoya-gradient`).

- **Models are named by ENCODE experiment accession.** `models` (and each gradient term's `model`) takes accessions such as `ENCSR000EOT` (K562 DNase-seq), validated against the bundled catalog of the configured `collection`. The default `collection` is `catv1`; set `collection="batv1"` and name the models (for example `ENCSR000EGM`, K562 CTCF) for ChIP-seq, since the default model belongs to CATv1.
- **BATv1 runs without a control track.** The ChIP-seq models were trained with the experiment's control signal as a second input, which these tools cannot take, so they receive an all-zero control: predictions are the sequence's own contribution, as the BATv1 release recommends, not a reconstruction of the observed track with its control biases.
- **Your own checkpoints work locally.** A path to a Cherimoya `.torch` file with the same 2,114 bp in, 1,000 bp out geometry can stand in for an accession; control tracks are zero-filled and output channels summed, as for BATv1. Remote devices reject paths.
- **Weights download on first use.** Each fold checkpoint (about 2.5 MB for CATv1, 0.2 MB for BATv1) is fetched from Hugging Face at a pinned revision into the managed model cache, and loaded checkpoints stay in the worker between calls.
- **Human GRCh38 only.** Every CATv1 and BATv1 model was trained on human ENCODE data; for another species, any model is a proxy.
- **Runs on CPU or GPU.** A GPU is much faster; on CPU expect tens of sequences per second per model.

## Tools

### Cherimoya Catalog (`cherimoya-catalog`)

- **The biosample and target filters are regular expressions.** They are case-insensitive; `biosample` matches the biosample term name and summary, so `hepat|liver` finds hepatocytes and liver tissue, and `target` matches the ChIP-seq target, so `^GATA1$` with `collection="batv1"` finds GATA1 experiments and `GATA` the whole family.
- **Defaults come from Chorus.** In CATv1, `is_default` marks the experiment [Chorus](https://github.com/pinellolab/chorus) resolves an (assay, biosample) to: the best fold 0 count Pearson, except 9 pairs pinned to the experiment behind Chorus's ChromBPNet models. BATv1 has no defaults yet, so `defaults_only` returns nothing there; rank its matches by `count_pearson_fold_0` and read `quality_flags`.
- **Perturbed experiments are hidden from searches by default.** Set `include_perturbed=True` to see them (8 in CATv1, 282 in BATv1); named `accessions` and `defaults_only` results are returned either way, and 4 of the CATv1 defaults (MCF-7, NAMALWA, SK-N-SH and WI38 DNase-seq) are perturbed experiments.
- **Read `quality_flags` before trusting a BATv1 model.** The release flags 268 experiments: `few_test_peaks`, `early_checkpoint` (a fold whose checkpoint is from epoch 0 or 1, with near-uninformative profiles), `nonpositive_test_pearson` and `small_training_set`.

### Cherimoya Score (`cherimoya-score`)

- **Sequences are 2,114 bp windows.** Pass exactly 2,114 bp, or a longer sequence with a `target_range` of at most 1,000 bp and the tool cuts the window.
- **Compare experiments with care.** Raw log counts scale with each experiment's sequencing depth, so the same value means different things in two experiments, and a BATv1 model run with an all-zero control predicts lower counts than the observed track.
- **Folds and strands are options.** The default runs fold 0; list more `folds` to average them, and set `reverse_complement_average=True` to average both strands.

### Cherimoya Predict (`cherimoya-predict`)

- **Choose the values.** `values="expected_counts"` returns predicted reads per base and `values="probabilities"` returns the profile shape, which sums to 1.
- **BATv1 profiles are summed over strands.** A ChIP-seq model predicts one distribution over the plus and minus strands; the tool adds the two, so the profile is the probability (or expected reads) of a read at each base on either strand.
- **Profiles cover the output window only.** Each profile spans `output_start` to `output_end` of the input sequence, the central 1,000 bp of the 2,114 bp context.

### Cherimoya Gradient (`cherimoya-gradient`)

- **Context fills the window.** `context_left`, the designed logits, and `context_right` must total 2,114 bp; only the designed segment receives a gradient.
- **The value is the raw log count, not a bounded transform of it.** Both quantities are ln(reads + 1), `log_counts` over the output window and `log_target_counts` over `target_start`..`target_end`. The gradient beside each is that count's own derivative. The saturating objective this tool used to compute internally is now a goal: `SigmoidGoal(direction="maximize", center=..., scale=...)` reproduces the former `direction="max"`, and a weight on the goal balances models against each other.
- **Pick the goal's centre per model.** Read counts depend on each experiment's sequencing depth, so a centre that saturates sensibly for one model will not for another. For the default model over hg38 cCREs the median `log_counts` is 4.5, which was the old `sigmoid_center` default; a target span shorter than 1,000 bp holds fewer reads. BATv1 models predict on a lower scale with their all-zero control, so center their goals on a `cherimoya-score` value of the starting sequence.
- **Each requested quantity is its own forward and backward.** Terms naming different models or folds load and run their own checkpoints, so asking for K terms costs K evaluations; terms are not fused into one objective.
- **Use `deterministic=True` for reproducible gradients.** The default Triton kernels are faster but do not repeat bit-for-bit on GPU.
