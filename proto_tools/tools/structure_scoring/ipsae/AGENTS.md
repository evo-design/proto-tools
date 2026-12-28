# IPSAE

## Toolkit Notes

These apply to every IPSAE tool in this toolkit (`ipsae-scoring`).

- **Outputs are returned as typed metric objects.** Each `IPSAEMetrics` result carries the five top-level scores, the `chain_pair_results` breakdown for every chain pair, and the headline `primary_metric` (`ipsae`). Results can be exported to JSON through the standard export method.

## Tools

### IPSAE Interface Scoring (`ipsae-scoring`)

- **The PAE matrix is required and must be attached at `structure.metrics["pae"]` as a square `list[list[float]]`.** The dimension should match the total residue count of the structure. The input is rejected when the matrix is missing or not square.
- **Per-residue pLDDT must be supplied via the B-factor column.** Structure predictors in proto-tools return the correct `b_factor_type` automatically, and `Structure.from_file()` auto-detects it for AlphaFold DB and ModelArchive files. For manually provided structures from other sources, pass `b_factor_type=BFactorType.PLDDT` (raw 0 to 100) or `BFactorType.NORMALIZED_PLDDT` (0 to 1) explicitly. The input is rejected when `b_factor_type` is any other value, since pDockQ and pDockQ2 would otherwise be computed incorrectly.
- **Missing or duplicated chains are rejected.** The binder chain must not also appear in `target_chains`, and every requested chain must be present in the structure. Single-character chain identifiers are also required because IPSAE reads PDB-format input. Multi-character mmCIF chain labels should be shortened with `Structure.to_pdb_with_chain_mapping()` before scoring.
- **The tool implementation does not check that the PAE matrix is aligned with the structure residue by residue.** It only confirms the matrix is square and two-dimensional. The caller is responsible for ensuring the PAE rows and columns match the residue order in the structure. A misaligned PAE matrix produces silently meaningless scores rather than an error.
- **The top-level scores report the symmetric maximum value for the binder-target interface.** The full directional and symmetric breakdown for every chain pair is available on `result.metrics.chain_pair_results`. When no symmetric pair matches the binder-target combination, the tool raises a `ValueError` listing the available chain pairs so the chain labels can be corrected.
- **`pae_cutoff` and `distance_cutoff` control the interface definition.** Both default to `10.0` Å. Lower values define a tighter interface and reduce the number of residues contributing to each score. Use a tighter cutoff when comparing interfaces of similar overall size or when assessing buried interfaces.
- **An empty interface returns zeros for every score.** When no residues fall within both cutoffs across the binder-target chain pair, every metric is `0.0`. Verify the chain identifiers and cutoff values before interpreting an all-zero result as a poor interface.
