# Structure Metrics

## Toolkit Notes

These apply to every Structure Metrics tool in this toolkit (`structure-metrics`).

- **Outputs are returned as typed metric objects.** Each `StructureQualityMetrics` entry carries `longest_alpha_helix` (integer residue count), `gyration_radius` (Å), `helix_pct`, `sheet_pct`, and `loop_pct` (all on the 0 to 100 scale). Results can be exported to CSV or JSON through the standard export method.
- **The tool implementation runs entirely in-process and uses CPU only.** Computation is performed in pure Python through Biotite, with no standalone environment or separate program invoked. Per-structure runtime is sub-second for typical protein sizes and scales linearly with the number of input structures.

## Tools

### Structure Quality Metrics (`structure-metrics`)

- **Inputs accept a list of `Structure` objects, file paths, or raw PDB or mmCIF content strings.** A single bare input is automatically wrapped in a list. Each item is coerced to a `Structure` before analysis.
- **All five metrics are computed over every chain of the input structure.** There is no per-chain breakdown at the tool level. To analyse a specific chain, extract that chain into its own `Structure` using `Structure.select_chain()` before passing it in.
- **Filter thresholds depend on the protein family.** A 50-residue alpha helix is a strong artifact signal for a typical globular protein but is normal for coiled-coil and fibrous proteins. A gyration radius above 45 Å indicates failed folding for a 1000-residue protein but is expected for naturally elongated proteins. Calibrate thresholds against known structures of the protein family being screened.
- **The `secondary_structure_percentages` summary and `longest_alpha_helix` use the same P-SEA assignment.** The helix percentage and longest contiguous helix length are derived from the same per-residue annotation, so a structure with `helix_pct=80` and `longest_alpha_helix=200` indicates that nearly the entire structure is one continuous helix.
