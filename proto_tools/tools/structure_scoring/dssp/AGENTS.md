# DSSP

## Toolkit Notes

These apply to every DSSP tool in this toolkit (`dssp-secondary-structure`).

- **Structure inputs accept either typed `Structure` objects or a path / coordinate string.** A field validator normalises raw paths and `Structure`-coercible values into `Structure` instances at input time. The wrapper writes each parsed structure to a temporary PDB file for the DSSP program and removes it after the call.
- **Outputs are returned as typed metric objects.** Each `DSSPSecondaryStructureMetrics` result carries the analysed chain identifier and the three secondary-structure percentages, with `helix_pct`, `sheet_pct`, and `loop_pct` constrained to the range 0 to 100. Results serialise to CSV or JSON through the standard export interface.

## Tools

### DSSP Secondary Structure (`dssp-secondary-structure`)

- **Select the chain to analyze, or leave `chain` empty to analyze the first chain.** `chain` is a `SingleChainSelection` (e.g. `"A"`); each input structure yields one result row for its selected chain. The input validator hard-errors when the selected chain is not present and lists the available chains. Omitting `chain` analyzes the first chain in the structure.
- **Structures with more than 62 chains are rejected.** The DSSP standalone runs on PDB-format text, which represents a chain identifier as a single character from `A-Z`, `a-z`, or `0-9`. Structures exceeding this limit cannot be dispatched through the wrapper.
- **Helix percentage counts DSSP states `H`, `G`, and `I`.** Sheet percentage counts state `E`. Loop percentage counts every remaining state, including `B`, `T`, `S`, the unassigned state, and the `P` polyproline-II state introduced in DSSP 4. The three percentages sum to 100 for the counted residues of the selected chain.
- **The first model is used for multi-model structures.** Only the first model parsed by Biopython contributes to the residue counts. To analyse a specific model in an NMR ensemble or a multi-state file, extract that model into its own `Structure` before passing it in.
