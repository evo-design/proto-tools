# TMalign

## Toolkit Notes

These apply to every TMalign tool in this toolkit (`tmalign-alignment`).

- **Outputs are returned as typed metric objects.** Each `TMalignMetrics` result carries both `tm_score_chain_1` and `tm_score_chain_2`, with `tm_score_chain_2` (normalised by the reference) as its `primary_metric`, and the output's `superposition` field carries the rotation/translation that overlays the query onto the reference (`None` if TMalign emitted no parseable matrix). Results can be exported to JSON through the standard export method.
- **Inputs accept a `Structure` object, a file path, or raw PDB or mmCIF content.** Each input is normalised to a `Structure` before scoring, and the corresponding PDB text is passed to TMalign through a temporary file.
- **TMalign runs on CPU and is fast enough for all-against-all comparison of large structure sets.** No GPU is used, and per-pair runtime scales with the product of the two chain lengths.

## Tools

### TMalign Structure Alignment (`tmalign-alignment`)

- **The two TM-scores differ when the query and reference have different lengths.** Each score is normalised by the length of the named chain, so the score normalised by the shorter chain is typically the larger of the two. Use the score normalised by the chain whose length matters for the comparison, typically the reference or target when ranking candidates against a fixed structure.
- **A TM-score above 0.5 indicates the structures share the same fold.** This threshold is statistically derived from a non-redundant analysis of the Protein Data Bank ([Xu and Zhang, 2010](https://doi.org/10.1093/bioinformatics/btq066)) and is the standard fold-similarity cutoff in the literature. Scores above 0.3 are significantly above random with a P-value below 0.001, while scores below 0.17 are indistinguishable from random pairs (the random-pair distribution is centred near a TM-score of 0.15).
- **TMalign is designed for monomeric protein chains.** Multi-chain assemblies are processed as a single chain and chain breaks are not preserved. For genuine multi-chain alignment use the [USalign](../usalign) tool in this category, which is built for protein complexes.
- **Very short inputs produce unreliable scores.** The TM-score `d0` length-normalisation factor is calibrated for chains of approximately 15 residues and above and saturates rapidly for shorter chains, so short-chain comparisons lose the standard topological interpretation. Restrict comparison to chains of meaningful length before drawing fold-level conclusions.
