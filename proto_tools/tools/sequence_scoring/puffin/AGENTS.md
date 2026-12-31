# Puffin

## Toolkit Notes

These apply to every Puffin tool in this toolkit (`puffin-prediction`, `puffin-interpretation`, `puffin-gradient`).

- **GPU recommended but not required.** All three tools run on CPU; `puffin-interpretation` is materially slower than `puffin-prediction` on either device because it backpropagates through every output position and motif.
- **Sequence input only.** The upstream CLI's coordinate / region / FASTA-file modes require an `hg38.fa` reference and are intentionally not wrapped; callers extract DNA themselves and pass it as a string.
- **All three tools share one persistent worker.** They dispatch against the same `puffin` toolkit and load the Puffin model once per worker process; switching between prediction and interpretation does not reload weights.

## Tools

### Puffin Prediction (`puffin-prediction`)

- **Per-base output length is `len(sequence) - 650`.** The model uses 325 bp of padding on each side; output coordinates run from 325 to `len(sequence) - 325` in the input frame.
- **Channel order is mirrored across strands.** The first 5 channels are FANTOM_CAGE+ → PRO_CAP+; the next 5 are PRO_CAP- → FANTOM_CAGE-. Index by name via `TRACK_NAMES.index(...)` rather than memorizing positions.
- **Outputs are in log scale.** Treat predicted values as `ln(count_scale_signal + 1)`. To compare two sequences, subtract. The difference is already in log space.

### Puffin Interpretation (`puffin-interpretation`)

- **`target_signal` picks which assay's prediction is decomposed.** Choose the one closest to the biological question; CAGE/RAMPAGE measure capped mRNA 5' ends, while GRO-cap/PRO-cap measure nascent transcription.
- **`reverse_strand` selects which strand head to interpret.** Defaults to forward; run it twice on the same input to analyze divergent or antisense promoters.
- **Motif dicts use strand-suffixed keys.** Access `motif_activations["TATA+"]` and `motif_activations["TATA-"]`, never the bare motif name. `MOTIF_NAMES` lists the 9 motif stems.

### Puffin Gradient (`puffin-gradient`)

- **Fixed flanks go in `context_left`/`context_right`, never in the relaxed matrix.** The model input is `context_left + candidate + context_right`; the contexts are encoded exactly as `puffin-prediction` encodes a string (`N` as 0.25 per base) and are never relaxed, so any `soft`/`hard` schedule leaves them intact. Only the candidate's `(L, 4)` rows are relaxed and carry gradient. With both contexts empty (the default) the candidate is the whole model input.
- **The model input needs at least 651 bp.** Puffin trims 325 bp from each end, so the scored output span is `len(context_left) + L + len(context_right) - 650` positions and anything shorter scores nothing. 325 bp of context on each side makes the output window exactly the candidate.
- **Position spans are 1-indexed, inclusive, and relative to the output window** of the full model input, not to the candidate. Output position `p` is candidate row `p + 325 - len(context_left)`. Leaving `position_start`/`position_end` unset covers the whole output window, and the term that comes back names the span actually averaged rather than the `None` that was asked for.
- **Tracks are named with a strand suffix.** `FANTOM_CAGE+` and `FANTOM_CAGE-` select the forward and reverse heads, which are distinct model channels; the ten names match `TRACK_NAMES`.
- **Several tracks share one forward pass.** Each requested quantity gets its own backward over that shared graph, so asking for K tracks costs one forward and K backwards rather than K of each.
