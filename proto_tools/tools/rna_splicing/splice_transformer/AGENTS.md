# SpliceTransformer

## Toolkit Notes

These apply to every SpliceTransformer tool in this toolkit (`splice-transformer-prediction`, `splice-transformer-gradient`).

- **The eighteen output channels follow a fixed order.** Channel 0 is the probability of neither site, channel 1 the acceptor probability, and channel 2 the donor probability, and these three form a softmax that sums to one. Channels 3 through 17 carry the per-tissue usage in the order adipose tissue, blood, blood vessel, brain, colon, heart, kidney, liver, lung, muscle, nerve, small intestine, skin, spleen, and stomach. The `SPLICE_TISSUE_CHANNEL_INDEX` mapping exported by the toolkit resolves a tissue name to its channel.
- **The prediction is returned as a nested list and is most convenient to work with as an array.** The `prediction` field has shape `[batch, 1000, 18]` and can be converted with `numpy.array(...)` for slicing by position or channel. Results can be exported to NumPy `.npy` or JSON through the standard export method.

## Tools

### SpliceTransformer Splicing Prediction (`splice-transformer-prediction`)

- **Sequence lengths are fixed by the published model and are enforced on input.** Every target sequence must be exactly 1,000 nucleotides and every left and right context must be exactly 4,000 nucleotides. Inputs of any other length are rejected before the model runs.
- **The target and its two contexts must come from the same genomic locus and be supplied in genomic order.** The model concatenates the left context, the target, and the right context into a single window, so a context drawn from a different region or assembled in the wrong order produces predictions that do not correspond to the intended locus.
- **The three input lists must contain the same number of sequences.** Each target is paired by position with one left context and one right context, and a mismatch in list length is rejected on input.
- **Acceptor and donor probabilities are most informative when read against the canonical [GT-AG rule](https://en.wikipedia.org/wiki/RNA_splicing).** Confident donor predictions are expected at GT dinucleotides and confident acceptor predictions at AG dinucleotides, so inspecting these positions helps confirm that a high score reflects a genuine splice site.
- **Tissue channels report usage rather than the presence of a splice site.** A position can carry a high acceptor or donor probability while showing strong usage in only a few tissues, so differential analysis across the tissue channels is the basis for identifying tissue-specific splicing.
- **The model was trained on human sequence and is intended for human loci.** Predictions on sequences from other species are not supported by the training data and should not be interpreted as reliable.

### SpliceTransformer Gradient (`splice-transformer-gradient`)

- **Only the target region is relaxed.** A candidate bundles the two fixed 4,000 bp flanking contexts with a `(1000, 4)` relaxed target matrix, so the returned gradient covers the target positions alone while both contexts still reach the model. The flanks shape the prediction but are not design variables.
- **Channels are named, not indexed.** `NEITHER`/`ACCEPTOR`/`DONOR` are the three splice classes (softmaxed across each other), and the fifteen tissue names select sigmoid-activated channels. The names resolve to the same indices the prediction tool reports.
- **Position spans are 1-indexed, inclusive, and relative to the target region.** Leaving `position_start`/`position_end` unset covers the whole region, and the term that comes back names the span actually averaged rather than the `None` that was asked for. A narrow span around a candidate splice site is usually what you want.
- **Gradients run through the whole model.** Upstream freezes the conv encoders with `torch.no_grad()` for training. That is removed here, so the gradient includes the encoders' sequence sensitivity rather than only the shallow path beside them. Predicted probabilities are unchanged.
- **Several channels share one forward pass.** Each requested quantity gets its own backward over that shared graph, so asking for K channels costs one forward and K backwards rather than K of each.
