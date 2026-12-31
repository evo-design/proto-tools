# Enformer

## Toolkit Notes

These apply to every Enformer tool in this toolkit (`enformer-prediction`, `enformer-gradient`).

- **Enformer runs on a GPU and downloads its published weights on first use.** The model parameters are retrieved from the hosted `enformer-official-rough` checkpoint the first time the tool runs and are reused on subsequent runs. A CUDA-capable GPU is recommended because the 196,608 base-pair context makes CPU inference slow.
- **Output coordinates are 0-based with exclusive ends, following the genomics interval convention rather than the 1-based residue numbering used elsewhere in proto-tools.** The `context_start`, `context_end`, `output_start`, and `output_end` fields locate the model window and the output-bin span within the source sequence using this convention.

## Tools

### Enformer Prediction (`enformer-prediction`)

- **Each input sequence must provide a full 196,608 base-pair model context.** A sequence supplied in exact-window form must be exactly this length. A longer sequence must be paired with a `target_range`, and the tool then extracts the model context window around that range. The tool does not pad missing context, so a sequence shorter than the model context without a target range is rejected.
- **`output_tracks` selects which of the model's tracks are returned and defaults to the single track at index 0.** The human head exposes 5,313 tracks and the mouse head exposes 1,643 tracks. Selecting only the tracks of interest, rather than all of them, keeps the returned activity matrix small and the analysis focused on the relevant assays.
- **`species` selects the human or mouse output head and defaults to human.** The track index meanings differ between the two heads, so the `output_tracks` indices should be chosen to match the selected species.
- **`batch_size` controls how many sequences are processed together on the GPU and defaults to 1.** Larger values increase throughput when many sequences are scored in one call, subject to the available GPU memory.
- **The output covers a 114,688 base-pair central window, narrower than the input context.** The 896 output bins span the central portion of the input, and the per-result `output_start` and `output_end` coordinates report exactly which part of the source sequence the bins cover. A feature of interest must fall within this central window to receive a prediction.

### Enformer Gradient (`enformer-gradient`)

- **Each candidate carries the whole context and only the designed positions.** Enformer reads a fixed 196,608 bp window, but a design problem usually varies a small part of it. A candidate bundles the full context `sequence`, the 1-indexed `positions` whose bases are relaxed, and a `(len(positions), 4)` `logits` matrix aligned to them, so the returned gradient covers only those positions while the surrounding context still reaches the model.
- **Bin spans are 1-indexed and inclusive** over the 896 output bins, each covering 128 bp. A term's score is the mean activity across its span, so widening the span smooths the objective.
- **Several tracks share one forward pass.** Each requested quantity gets its own backward over that shared graph, so asking for K tracks costs one forward and K backwards rather than K of each.
- **`max_chunk_size` is 1.** A forward pass over a 196,608 bp context plus its backward pass is already large, so candidates are dispatched one at a time and fan out across devices rather than batching within a worker.
- **`species` picks the output head.** Human exposes 5,313 tracks, mouse 1,643; a term's `track` indexes the selected head.
