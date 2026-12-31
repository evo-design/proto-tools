# ESMFold

## Toolkit Notes

These apply to every ESMFold tool in this toolkit (`esmfold-prediction`, `esmfold-gradient`).

- **Requires a GPU.** Both tools run ESMFold through a PyTorch backend and need an NVIDIA GPU (roughly 16 GB of VRAM or more for longer sequences); CPU execution is not practical.
- **`max_batch_residues` is a starting cap, not a hard ceiling.** On CUDA OOM the wrapper halves the cap (floor = longest single complex) and re-splits the offending sub-batch, so the default `1200` is usually fine to leave in place.
- **MSA-free and single-sequence.** ESMFold folds from one sequence with no alignment or template search. Accuracy is generally lower than MSA-based methods on targets where a deep, diverse MSA would help.
- **`num_recycles` (default `4`) applies to both tools.** Each recycling iteration refines the structure; raising it improves accuracy at higher runtime.

## Tools

### ESMFold Structure Prediction (`esmfold-prediction`)

- **No MSA or template search is used.** ESMFold does not incorporate MSAs into the prediction. There is no `use_msa` option (unlike other structure predictors), and passing one raises an error; the inherited `msas` input, by contrast, is ignored if supplied, with a logged warning.
- **Multi-chain complexes are approximated with an internal glycine linker.** `chain_linker` (default 25 glycines) joins chains before folding and is stripped from the output; this works best for homomeric assemblies and is unreliable for true hetero-complexes. Use AlphaFold3, Boltz2, Chai-1, or Protenix for those.
- **Protein sequences only, with a hard cap of 2,400 residues per complex.** DNA, RNA, and ligands are not supported; `X` is allowed for unknown residues. The cap is enforced against the linked length actually folded: the sum of all chain residues plus the inter-chain `chain_linker` inserted between them (`len(chain_linker) * (chains - 1)`, 25 residues per junction by default). A multi-chain complex whose bare residues sum to just under 2,400 can still exceed the cap.
- **Confidence is reported as pLDDT, pTM, and PAE.** Average pLDDT (0 to 1) is the primary per-structure quality metric; set `include_pae_matrix` to attach the full per-residue PAE matrix.

### ESMFold Gradient (`esmfold-gradient`)

- **One pass per call; this tool is not an optimization loop.** It evaluates a single relaxed sequence. Drive it from a sequence-design optimizer, or call it repeatedly, to actually design a sequence.
- **`compute_gradient` defaults to `True`.** It runs a forward and backward pass and returns the gradient with respect to the input logits; set it `False` for forward-only scoring (`gradient=None`). The loss, metrics, and predicted structure are identical in both modes.
- **`gradient_terms` selects which confidence quantities to differentiate.** Name them (`"plddt"`, `"ptm"`, `"pae"`), pass the term classes, or pass instances; the default is `["plddt"]`, and `ESMFoldGradientConfig.supported_terms()` lists what is available. Each selected quantity comes back with its own raw value and its own gradient, so asking for several costs one backward pass each over a shared forward.
- **The quantities are reported in their own units, not as objectives.** pLDDT and pTM are the model's own scores and are better when larger; PAE is a mean error in angstroms and is better when smaller. How they trade off is a goal applied afterwards. Maximize pLDDT, and put PAE on a comparable capped scale with `ClippedLinearGoal(scale=1 / 31.75, ceiling=1.0)`.
- **`logits` and the returned `gradient` share canonical amino-acid order `ACDEFGHIKLMNPQRSTVWY`.** Every chain listed in `target_chain_indices` must have length `len(logits)`; non-target chains fold normally with their fixed sequences.
- **`temperature`** controls how the input logits are converted into amino acid probabilities using `softmax(logits / temperature)`. Lower temperatures make the distribution more concentrated around the most likely amino acid at each position, while higher temperatures produce more uniform distributions. The default is `1.0`, and the returned gradient is calculated with respect to the input logits. `soft` and `hard` then control how that relaxed state reaches the model.
- **Advanced option:** `temperature=None` skips softmax and treats the input as probabilities rather than logits. Most users should leave the default in place. In this case, each row must contain nonnegative values that sum to 1, and the returned gradient is calculated with respect to those probabilities. This is generally less convenient for gradient-based optimization because updating probabilities directly can cause them to become negative or no longer sum to 1. Optimizing logits avoids this issue, since softmax always produces a valid probability distribution. However, working directly with probabilities can be useful when using an optimizer designed for probability distributions or when exact zero probabilities are needed to exclude particular tokens.
- **`soft` and `hard` control the relaxation.** The default (`soft=1.0`, `hard=0.0`) feeds pure softmax probabilities. Set `hard=1.0` for a straight-through estimator. The forward pass sees a hard one-hot while gradients still flow through the probabilities. Lowering `soft` blends the raw input matrix in, which is differentiable but outside the model's training distribution.
