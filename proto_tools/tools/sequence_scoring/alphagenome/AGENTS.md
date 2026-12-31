# AlphaGenome

## Toolkit Notes

- **The model weights are gated.** Running any tool requires accepting the AlphaGenome Terms of Use and authenticating with a HuggingFace access token, and use is restricted to non-commercial scientific research.
- **Coordinates are 0-based and half-open.** Genomic intervals follow the [BED](https://en.wikipedia.org/wiki/BED_(file_format)) convention used throughout genome browsers, where the start is inclusive and the end is exclusive.
- **Context lengths are fixed.** AlphaGenome operates at 16,384, 131,072, 524,288, and 1,048,576 base pairs. Intervals that do not already match one of these lengths are centered and resized up to the smallest supported length that contains them, and longer windows capture more distal regulation at higher compute cost.
- **Output can be filtered by tissue and organism.** The prediction tools restrict their tracks to particular cell types or tissues through ontology CURIEs such as [UBERON](https://en.wikipedia.org/wiki/Uberon), CL, and EFO terms, and every tool runs against either the human or mouse genome through the organism setting.

## Tools

### Predict Intervals (`alphagenome-predict-intervals`)

- **The requested outputs are configurable.** Any combination of the available output types may be requested together in a single call.
- **Center the feature of interest.** The model has the most flanking context in both directions at the center of the requested interval, so predictions are best supported there.

### Predict Sequences (`alphagenome-predict-sequences`)

- **Raw sequences are not resized.** Each sequence must already be exactly one of the supported context lengths (16,384 / 131,072 / 524,288 / 1,048,576 bp). To score a shorter region, pad it with flanking context up to the nearest supported length, or use **Predict Intervals** with genomic coordinates, which fetches and resizes the reference context automatically.
- **Only DNA bases are accepted.** Sequences may contain only the bases A, C, G, T, and N.

### Predict Variants (`alphagenome-predict-variants`)

- **The variant must lie within the interval.** A wider interval captures more of the distal regulatory consequences of the variant.
- **Use variant scoring for a ranked summary.** When only effect-size magnitudes are needed, the variant scoring operation is more direct than reading the raw tracks.

### Score Variants (`alphagenome-score-variants`)

- **`variant_scorers` defaults to the full recommended set.** Leaving it unset gives broad coverage but takes longer, while naming individual scorers restricts the analysis to the assays that matter for the question.
- **The `_ACTIVE` suffix changes what is measured.** Standard scorers report the directional change between alleles (the log fold change of the alternate against the reference), whereas `_ACTIVE` scorers report the absolute activity level of the stronger allele and are non-directional.

### Score Intervals (`alphagenome-score-intervals`)

- **Interval scoring is gene-centric.** It depends on a wide region of context, so intervals must be large enough to contain the surrounding gene. Very short intervals are not suitable.

### Score ISM Variants Batch (`alphagenome-score-ism-variants-batch`)

- **Keep the mutagenesis window narrow.** The sub-window must lie fully inside the surrounding interval, and because the number of scored substitutions grows with its width, windows of tens to low hundreds of bases keep each run tractable.
- **An existing variant can be applied first.** A known variant may be set before mutagenesis to explore how it changes the local sensitivity landscape.
