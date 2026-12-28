# pDockQ2

## Toolkit Notes

These apply to every pDockQ2 tool in this toolkit (`pdockq2`).

- **Outputs are returned as typed metric objects.** Each `PDockQ2Metrics` result carries the overall `pdockq2` score (0 to 1), `avg_interface_plddt` (0 to 100 pLDDT scale), `avg_interface_pae` (0 to 1 normalised confidence), and `num_interface_contacts` (integer count) together with a per-chain `interfaces` breakdown. The headline `primary_metric` is `pdockq2`, and results can be exported to JSON through the standard export method.
- **The tool implementation runs entirely in-process and uses CPU only.** The scoring formula is re-implemented in pure Python with numpy, and no standalone environment or separate program is invoked. Per-call runtime is sub-second for typical complex sizes and scales quadratically with the total residue count because of the all-against-all CA-CA distance computation.

## Tools

### pDockQ2 Interface Quality (`pdockq2`)

- **The PAE matrix is required and must be attached at `structure.metrics["pae"]` as a square `list[list[float]]` whose dimension matches the total residue count of the structure.** The input is rejected when the matrix is missing, not square, or of the wrong dimension.
- **Per-residue pLDDT must be supplied via the B-factor column.** Structure predictors in proto-tools return the correct `b_factor_type` automatically, and `Structure.from_file()` auto-detects it for AlphaFold DB and ModelArchive files. For manually provided structures from other sources, pass `b_factor_type=BFactorType.PLDDT` (raw 0 to 100) or `BFactorType.NORMALIZED_PLDDT` (0 to 1) explicitly. The input is rejected when `b_factor_type` is any other value, since the published sigmoid was fit on a 0 to 100 pLDDT scale.
- **A pDockQ2 score above 0.23 corresponds to the "Acceptable" DockQ quality class.** The thresholds derive from the underlying DockQ measure ([Basu and Wallner, 2016](https://doi.org/10.1371/journal.pone.0161879)): scores above 0.49 correspond to "Medium" quality and scores above 0.80 to "High" quality. Scores below 0.23 typically reflect either low interface pLDDT or high cross-chain PAE.
- **The overall score is the mean of `pmidockq` over target chains that contact the binder chain.** When no target chain in `target_chains` is within the distance cutoff of `binder_chain`, the overall score is set to `0.0`, `num_interface_contacts` is reported as `0`, and a warning is logged. Verify the chain identifiers and the cutoff before interpreting an all-zero result as a poor interface.
- **`distance_cutoff` controls the CA-CA contact distance used to define interface residues.** The wrapper default of `10.0` Å is more permissive than the `8.0` Å default used by the Elofsson Lab reference implementation against which the published sigmoid was calibrated. The qualitative DockQ-quality interpretation still applies at `10.0` Å, but quantitative scores will not exactly match the published values. Set `distance_cutoff=8.0` for scores that match the original pDockQ2 calibration. The PAE normalisation distance inside the sigmoid is independently fixed at 10 Å per the published formula and is not affected by this setting.
- **The interface pLDDT is contact-pair weighted, not residue-deduplicated.** A residue that contacts `k` cross-chain partners contributes its pLDDT `k` times to the interface mean. This matches the published pDockQ2 definition and is preserved by the wrapper.
- **The per-chain breakdown is available on `result.metrics.interfaces`.** Each `InterfacePDockQ2` entry exposes `chain_id`, `neighbor_chains`, `if_plddt` (0 to 100 pLDDT scale), `norm_pae` (0 to 1 normalised confidence, higher is more confident), and `pmidockq` (0 to 1 DockQ-scale prediction) for one chain. Inspect this list when debugging multi-chain targets or when the overall mean masks variation across interfaces.
