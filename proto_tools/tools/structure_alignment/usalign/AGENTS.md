# USalign

## Toolkit Notes

These apply to every USalign tool in this toolkit (`usalign-alignment`).

- **Outputs are returned as typed metric objects.** Each `USalignMetrics` result carries both `tm_score_structure_1` and `tm_score_structure_2`, and the output's `superposition` field carries the rotation/translation that overlays the query onto the reference (`None` if USalign emitted no parseable matrix). Results can be exported to JSON through the standard export method.
- **Inputs accept a `Structure` object, a file path, or raw PDB or mmCIF content.** Each input is normalised to a `Structure` before scoring, and the corresponding PDB text is passed to USalign through a temporary file.
- **USalign runs on CPU and is fast enough for batch comparison of large structure sets.** No GPU is used, and per-pair runtime scales with the combined length of the two structures and the number of chains.

## Tools

### USalign Structure Alignment (`usalign-alignment`)

- **The two TM-scores differ when the query and reference have different total lengths.** Each score is normalised by the length of the named structure (summed across all aligned chains), so the score normalised by the shorter structure is typically the larger of the two. Use the score normalised by the structure whose length matters for the comparison, typically the reference or target when ranking candidates against a fixed structure.
- **A TM-score above 0.5 indicates the structures share the same fold or complex architecture.** This threshold is statistically derived from a non-redundant analysis of the Protein Data Bank ([Xu and Zhang, 2010](https://doi.org/10.1093/bioinformatics/btq066)) and is the standard fold-similarity cutoff in the literature. The same interpretation applies to monomers, multimers, and nucleic acid structures.
- **For single-chain protein-only inputs, prefer the [TMalign](../tmalign) tool.** TMalign runs the original single-chain TM-score alignment algorithm and is faster for guaranteed single-chain protein inputs. USalign is the appropriate choice when either input may be multi-chain or may contain nucleic acid residues.
- **The tool always runs in multi-chain oligomeric mode (`-mm 1`) and aligns every chain of the first model in each input (`-ter 1`).** This is the recommended mode for complex structure comparison and is also valid for monomer inputs. Molecule type is auto-detected from the input residues, so the same call handles proteins, RNA, DNA, and mixed assemblies without explicit configuration.
- **Multi-chain inputs should carry distinct chain identifiers.** The chain-to-chain mapping algorithm uses the chain IDs from the input PDB to track the joint alignment, so duplicated or missing chain IDs in a multi-chain input can result in suboptimal chain pairings.
