# PyMOL RMSD

## Toolkit Notes

These apply to every PyMOL RMSD tool in this toolkit (`pymol-rmsd-alignment`).

- **Outputs are returned as typed metric objects.** Each `PyMOLRMSDMetrics` result carries the post-alignment `rmsd` together with the method-specific metrics described under Usage Tips, and the output's `superposition` field carries the rotation/translation that overlays the mobile structure onto the target (`None` if PyMOL returned no object matrix). The headline `primary_metric` is `rmsd`, and results can be exported to JSON through the standard export method.
- **Inputs accept a `Structure` object, a file path, or raw PDB or mmCIF content.** Each input is normalised to a `Structure` before scoring, and the corresponding PDB text is passed to PyMOL through a temporary file.

## Tools

### PyMOL RMSD Alignment (`pymol-rmsd-alignment`)

- **`method` selects the alignment routine and should match the expected sequence relationship between the two inputs.** The default `cealign` runs the Combinatorial Extension algorithm and is appropriate for proteins with low sequence similarity. `align` performs a sequence alignment followed by structural superposition and iterative outlier rejection, and is more appropriate when the two inputs share substantial sequence identity.
- **`cealign` and `align` populate different metric fields.** A `cealign` call returns `rmsd` and `aligned_length` (the length of the CE alignment in CA atoms, equivalent to aligned residues since `cealign` operates only on CA atoms). An `align` call returns `rmsd` (after refinement), `aligned_atoms`, `alignment_cycles`, `alignment_score`, `pre_refinement_rmsd`, `pre_refinement_aligned_atoms`, and `aligned_residues`. Metric fields that do not apply to the selected method are returned as `None`.
- **`target_selection` and `mobile_selection` accept arbitrary PyMOL selection strings.** The defaults select the full target and mobile objects. Pass a refined selection such as `"target and name CA"` or `"target and chain A"` to restrict the alignment to a specific residue subset, chain, or atom set. Selection syntax follows the standard PyMOL grammar documented on the [PyMOL Wiki](https://pymolwiki.org/index.php/Selection_Algebra).
- **A failed alignment returns `failure_rmsd` rather than raising an exception.** When PyMOL cannot align the two structures (for example, when the structures are too dissimilar for CE to converge), the call returns the configured `failure_rmsd` value (default `999.0`) and attaches the underlying error message to the result metadata as `alignment_error`. This sentinel-value approach lets calling code distinguish a failed alignment from a near-zero RMSD between two essentially identical structures.
