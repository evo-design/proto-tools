# MAFFT

## Toolkit Notes

These apply to every MAFFT tool in this toolkit (`mafft-align`).

- **Outputs are returned as typed `MSA` objects.** The `msa` field of `MafftOutput` exposes the aligned sequences, their identifiers, alignment dimensions, column-level conservation statistics, and gap-statistics properties. The result serialises to FASTA or A3M through the standard export interface.

## Tools

### MAFFT Alignment (`mafft-align`)

- **`align_method="auto"` is the default and lets MAFFT select an algorithm based on input size.** Use `localpair` for sequences with a single conserved domain flanked by variable regions, `globalpair` for full-length homologs of similar length, and `genafpair` for multi-domain sequences separated by long unalignable regions. The `*pair` variants run in O(N^2) time and are appropriate for up to a few hundred sequences.
- **`max_iterations=0` (the default) skips iterative refinement.** Raise it to enable the full `*-INS-i` refinement pipeline when paired with one of the `*pair` methods. A value around `1000` is appropriate for high-accuracy alignments of small to medium datasets.
- **`threads=1` is the default; raise it on large alignments.** MAFFT parallelises both the all-against-all distance computation and the iterative refinement passes, so increasing the thread count yields substantial wall-time reductions on alignments of hundreds of sequences or longer.
- **Inputs must contain at least two non-empty sequences.** The input validator hard-errors otherwise. Auto-generated identifiers default to `seq_0`, `seq_1`, and so on when `sequence_ids` is omitted.
- **`extra_args` accepts verbatim `mafft` CLI tokens.** Pass any CLI flag not exposed as a typed field through this list (for example `["--retree", "3", "--reorder"]` to control the guide-tree rebuild schedule). Tokens are inserted before the input FASTA path and take precedence over MAFFT's own defaults.
