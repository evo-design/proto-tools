# FAMPNN

## Toolkit Notes

These apply to every FAMPNN tool in this toolkit (`fampnn-sample`, `fampnn-pack`, `fampnn-score`, `fampnn-score-all-mutations`).

- **Residues FAMPNN's parser cannot read are designed around, not refused.** Its parser skips a `HETATM` residue whose name is outside its modified-residue table, and any residue with no atom in the 37-atom AlphaFold set. The design covers the whole chain, with those residues at their input identity and recorded in `chains[].modifications`.
- **`psce` has one entry per residue of the design, `None` where the model packed nothing.** It is indexable by chain position. `avg_psce` is the mean over the residues that have a value.
- **Scoring positions are the structure's, not the model's.** `fampnn-score-all-mutations` keys results by position in the structure, so a key names the residue you would find at that position in your own file. `fampnn-score` takes mutation positions the same way; one naming a residue the parser cannot read cannot be scored, so it is omitted from the returned `mutations` and `scores` with a warning, and the rest of the batch is scored normally.

- **Requires a GPU.** The diffusion-based sidechain model is not practical on CPU.
- **Each tool already defaults `model_variant` to the right checkpoint.** `0.3` for design (`fampnn-sample`), `0.0` for packing (`fampnn-pack`), and `0.3_cath` for scoring (`fampnn-score`, `fampnn-score-all-mutations`). Each checkpoint is trained and calibrated for its own task, so reusing one across tasks degrades results.

## Tools

### FAMPNN Sampling (`fampnn-sample`)

- **`psce_threshold` (default `0.3`) controls which generated sidechains the model conditions on.** FAMPNN designs by iterative unmasking, and at each step only sidechains whose predicted error (pSCE, in angstroms) falls below this threshold are kept as context for decoding the remaining residues. Sidechains the model is less certain about (pSCE at or above the threshold) are not used as context, so low-confidence placements do not bias later predictions. Lower it to condition only on the most confident sidechains. Raise it to let more, lower-confidence sidechains inform the design.
- **`fixed_positions` and `fixed_sidechain_positions` are different settings.** `fixed_positions` holds a residue's amino-acid identity, while `fixed_sidechain_positions` instead conditions on its existing sidechain coordinates. Both are per chain and indexed from 1 to match biological residue selection conventions.
- **`seq_only` (default `False`) skips sidechain co-generation.** Setting it `True` is faster but gives up the full-atom modeling that distinguishes FAMPNN, so leave it off unless you only need a sequence.
- **Output is structured per design.** `output.design_sets[i].complexes[j]` is a `FAMPNNDesign` with `.chains`, the full-atom `.structure`, and `.metrics["avg_psce"]`. `FAMPNNDesigns` are a `Complex` subclass and can be passed directly to structure predictors.

### FAMPNN Sidechain Packing (`fampnn-pack`)

- **pSCE tells you which sidechains to trust.** It is the predicted per-atom sidechain error in angstroms, so high-pSCE residues are the ones to inspect or rebuild.
- **Lower `batch_size` if you run out of GPU memory.** It defaults to `16` samples per forward pass. Reduce it for large structures.

### FAMPNN Mutation Scoring (`fampnn-score`)

- **Mutation strings are 1-indexed and colon-joined.** Use `A1V` for a single mutation and `A1V:G5L` for a multi-site variant. The position is counted from 1.
- **`seq_only` (default `False`) removes sidechain context.** Leaving it off scores with full-atom context, which is the point of FAMPNN. Set it `True` only for a faster, weaker backbone-style score.

### FAMPNN Score All Mutations (`fampnn-score-all-mutations`)

- **Lower `batch_size` if you run out of GPU memory.** It defaults to scoring `16` positions per forward pass, which dominates memory for large proteins.
- **Scores are log-likelihood ratios relative to the native residue.** Positive values mean the substitution is favored over the wild-type residue under the model, so rank candidates by score rather than reading absolute values.
