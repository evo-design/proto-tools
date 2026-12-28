# Borzoi

## Toolkit Notes

These apply to every Borzoi tool in this toolkit (`borzoi-prediction`, `borzoi-ensemble`, `borzoi-gradient`).

- **A CUDA GPU is required.** All three tools run on GPU, and human prediction uses FlashAttention kernels that are available only on CUDA hardware. The model checkpoints are downloaded from Hugging Face on first use and cached for subsequent runs.
- **Input sequences accept only the bases A, C, G, T, and N.** Other characters are rejected during validation. The base N is permitted but encoded as the absence of any base, so a high N content reduces prediction quality and is best minimized.
- **Predicted values are the model's raw track-activity outputs, returned without any additional post-processing.** Higher values correspond to stronger predicted signal. The values are best used for relative comparisons, for example between alleles or across positions, rather than as absolute experimental counts.
- **Output bins map to source coordinates through the reported window.** Each result reports the output-bin span in source-sequence coordinates at a resolution of 32 bp per bin, so a bin index can be converted to a genomic position using the output start and the bin resolution.

## Tools

### Borzoi Prediction (`borzoi-prediction`)

- **Exact-window inputs must be exactly 524,288 bp.** When no target range is supplied, the provided sequence is treated as the literal model input and is rejected unless it matches the model context length. A longer genomic region should instead be paired with a target range so the tool can extract the fixed window.
- **A target range places a region of interest inside the output bins.** Extraction is aligned to the start of the requested range rather than centered, and the window shifts left near the right edge of the source sequence so the full range remains covered. The returned context and output coordinates report where the model window landed in source coordinates.
- **The region of interest is most informative near the center of the input window.** Predictions degrade toward the edges of the 524,288 bp context, so a target gene or variant is best positioned close to the midpoint of the supplied window.
- **The `species` setting selects the checkpoint family.** A value of `"human"` loads the FlashAttention Flashzoi checkpoints and requires a CUDA device, while `"mouse"` loads the standard Borzoi checkpoints. The two heads predict different track panels, so the species must match the organism of the input sequence.
- **`output_tracks` selects which assays are returned.** Track indices address the full Borzoi output panel (7611 human, 2608 mouse). Selecting a small set of relevant tracks is appropriate when only specific assays inform the analysis.
- **`avg_output_tracks=True` collapses the selected tracks into a single composite signal.** This default is appropriate when a single objective is needed, for example when combining related assays into one optimization score. A value of `False` returns one row per requested track when per-assay resolution is required.

### Borzoi Ensemble (`borzoi-ensemble`)

- **The ensemble runs four full forward passes per sequence.** Inference therefore takes roughly four times as long as a single replicate. The single-replicate tool is appropriate for iteration, and the ensemble is appropriate for the final reportable result.
- **Confidence is read from agreement across replicates.** A low spread across the four predictions at a bin indicates a robust signal, while a high spread indicates lower model confidence at that position. The per-replicate predictions are returned in full so any dispersion statistic can be computed downstream.
- **Replicate selection is not exposed for the ensemble.** All four replicates are always evaluated. The single-replicate tool is the appropriate choice when only one specific replicate is needed.
- **The species, track-selection, and averaging behavior match the single-replicate tool.** The same `species`, `output_tracks`, and `avg_output_tracks` guidance applies, and the ensemble inherits the same input modes and coordinate reporting.

### Borzoi Gradient (`borzoi-gradient`)

- **Each candidate carries the whole context and only the designed positions.** Borzoi reads a fixed 524,288 bp window, but a design problem usually varies a small part of it. A candidate bundles the full context `sequence`, the 1-indexed `positions` whose bases are relaxed, and a `(len(positions), 4)` `logits` matrix aligned to them, so the returned gradient covers only those positions while the surrounding context still reaches the model.
- **Bin spans are 1-indexed and inclusive** over the 6,144 output bins, each covering 32 bp. A term's score is the mean activity across its span, so widening the span smooths the objective.
- **Several tracks share one forward pass.** Each requested quantity gets its own backward over that shared graph, so asking for K tracks costs one forward and K backwards rather than K of each.
- **`max_chunk_size` is 1.** A single forward pass over a 524,288 bp context plus its backward pass is already large, so candidates are dispatched one at a time and fan out across devices rather than batching within a worker.
- **Human uses FlashAttention.** As with prediction, `species="human"` requires a CUDA device.
