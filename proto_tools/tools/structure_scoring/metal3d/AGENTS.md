# Metal3D

## Toolkit Notes

These apply to every Metal3D tool in this toolkit (`metal3d-prediction`).

- **Structure inputs accept typed `Structure` objects or path / coordinate strings.** The wrapper writes PDB text to the standalone worker and remaps temporary PDB-safe chain identifiers back to the original chain identifiers in the returned residue probabilities.
- **Outputs are returned as typed metric objects.** Each result carries `pmetal`, a `found` flag, clustered `sites`, optional `residue_probabilities`, and an `annotated_structure`. JSON and PDB export are supported through the standard export interface.

## Tools

### Metal3D Prediction (`metal3d-prediction`)

- **`model_checkpoint` (default `metal3d-original`) selects the network.** `metal3d-original` is the published Metal3D zinc model. `metal3d-cat` and `metal3d-clean` are dEVA's retrained variants on a modified architecture; choose `metal3d-cat` when scoring catalytic metal sites.
- **Pass `candidate_residues` when the pocket is known.** Candidate filtering reduces the scored residue set and returns per-residue probabilities for the configured pocket positions.
- **Tune `probability_threshold` for reporting, not model inference.** The model always produces grid probabilities; the threshold controls which clustered sites are returned and whether the top zinc site is appended to the annotated PDB.
- **Use persistent tool instances for repeated calls.** The worker keeps the selected checkpoint loaded when reused through `ToolInstance.persist_tool("metal3d")`.
