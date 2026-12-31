# PyRosetta

## Toolkit Notes

These apply to every PyRosetta tool in this toolkit (`pyrosetta-energy`, `pyrosetta-interface-analyzer`, `pyrosetta-relax`, `pyrosetta-sap`, `pyrosetta-sasa`).

- **Every tool accepts a list of inputs in a single call.** The scoring, relaxation, and SASA tools take a list of `ScoringStructureInput` entries, and the interface analyzer takes a list of `InterfaceStructureInput` entries. Each entry independently accepts a `Structure` object, a file path, a PDB or mmCIF content string, or a dict shorthand. A single bare input is automatically wrapped in a list. Results are returned in the same order as the inputs.
- **The four scoring and interface-analyzer tools share an opt-in `pre_relax_structures` preprocess that runs `pyrosetta-relax` first.** Set `pre_relax_structures=True` and optionally pass a `PyRosettaRelaxConfig` to relax every input structure before scoring. The framework's preprocess hook dispatches `pyrosetta-relax` and substitutes the relaxed structures, so there is exactly one FastRelax implementation in the codebase.
- **Per-residue output uses 1-indexed positions consistent with PDB numbering.** Residue indices in the per-residue energy and per-residue SASA breakdowns correspond directly to the residue numbers in the input structure.

## Tools

### PyRosetta Energy Score (`pyrosetta-energy`)

- **Compare REU values only across variants of the same protein with the same score function.** Rosetta energies are not absolute thermodynamic quantities and do not transfer across proteins of different sizes or across different score function settings. Switching `scorefxn` from `ref2015` to `beta_nov16` produces a different scale and the values are not comparable.
- **`beta_nov16` score functions enable Rosetta's `-corrections::beta_nov16` parameters for the whole process.** Other score functions, including `ref2015`, run without them. Changing `scorefxn` therefore restarts a persistent PyRosetta worker (a few seconds of re-initialization).
- **Run with `pre_relax_structures=True` when scoring raw predicted complexes.** Predicted structures from AlphaFold, Chai, Boltz, and similar tools commonly carry steric clashes that produce extremely high `fa_rep` values and dominate the total energy. Relaxing first resolves these clashes so the other energy terms become interpretable.
- **Chain selection filters the per-residue breakdown only.** When `chains_to_score` is set on a `ScoringStructureInput`, `total_energy` and `energy_terms` are still computed on the full pose. Each per-residue energy reflects that residue's contribution within the full complex, including pair interactions with the unselected chains. Score a chain in isolation by extracting it into its own `Structure` first.

### PyRosetta Interface Analyzer (`pyrosetta-interface-analyzer`)

- **The seven always-on metrics span well-defined ranges.** `interface_sc` is in 0 to 1 (higher is better fit), `interface_packstat` is in 0 to 1 (higher is better packing), `interface_hydrophobicity` is in 0 to 100 (percent apolar plus aromatic interface residues), `surface_hydrophobicity` is in 0 to 1 (apolar plus aromatic fraction of the binder surface), `interface_hbonds` is an integer count, `interface_dSASA` is in Å², and `interface_dG` is in REU (more negative indicates more favourable binding).
- **`delta_unsat_hbonds` requires DAlphaBall and is reported as `None` when the SASA dependency is unavailable.** The Rosetta `BuriedUnsatHbonds` filter uses DAlphaBall for accurate buried-surface SASA. The standalone environment installs DAlphaBall when possible. When the metric is `None`, the rest of the seven always-on metrics are still produced normally.
- **Relax raw predicted complexes before reading the energy-derived metrics.** `interface_dG` and `interface_packstat` are sensitive to steric clashes in unrelaxed structures. Set `pre_relax_structures=True` on the configuration to run FastRelax first, or call `pyrosetta-relax` explicitly and pass the relaxed structure back in.
- **Chain labels follow the input format.** PDB stores chain IDs as a single character, while mmCIF accepts multi-character labels. The tool transparently shortens multi-character labels to single characters when dispatching to PyRosetta and restores the originals in the output.

### PyRosetta FastRelax (`pyrosetta-relax`)

- **`relax_cycles` defaults to `1` and accepts integer values from 1 to 15.** A single FastRelax cycle matches the default used by the Germinal binder-design pipeline and is appropriate for most filter-cascade applications. Increase to 5 to 15 for higher-quality convergence at proportional runtime cost.
- **`constrain_to_start=True` (the default) prevents FastRelax from drastically altering the structure.** This adds a coordinate-constraint term to the relax score function so atoms stay near their input positions. Set to `False` for unconstrained minimisation when the goal is to find the nearest energy minimum.
- **Additional FastRelax controls are available on `PyRosettaRelaxConfig`.** Pass `disable_jumps=True` to lock the inter-chain rigid-body degrees of freedom during relaxation, `align_to_start=True` to superpose the relaxed pose back onto the starting pose after relaxation, or `copy_b_factors_from_start=True` to copy the per-residue B-factor values from the input.

### PyRosetta SAP Score (`pyrosetta-sap`)

- **SAP is size-dependent and only meaningfully compared across variants of the same protein.** Larger proteins naturally have higher absolute SAP values because more total surface area contributes. Comparisons across different proteins or different chain compositions are not informative.
- **`chains_to_score` controls which residues contribute to the score.** Setting `chains_to_score=["A"]` on a `ScoringStructureInput` restricts the SAP sum to residues of chain A. The full structure is still loaded so the surrounding context informs the burial calculation, but only the selected chain's atoms contribute to the score.

### PyRosetta SASA (`pyrosetta-sasa`)

- **`probe_radius` defaults to 1.4 Å.** This is the conventional water probe radius. Larger probe values are sometimes used to approximate the accessibility seen by larger solvent molecules or interaction partners.
- **Per-residue SASA values near 0 indicate fully buried residues.** Values above approximately 100 Å² indicate significant solvent exposure for a typical residue. Combine with residue identity to identify exposed hydrophobic residues as aggregation hotspots.
- **Total SASA scales with protein size.** Normalise by residue count or surface area when comparing across proteins of different sizes.
- **Prefer `hydrophobic_sasa_sc` when ranking designs on a shared backbone.** Backbone area dominates the hydrophobic total (roughly three quarters of it on a typical monomer) and tracks fold and chain length rather than sequence, so it masks the differences between designs. The sidechain component responds to sequence choice, which is what a redesign changes.
- **Apolar surface is classified per atom, counting carbon and sulfur.** This is Rosetta's own definition, applied per atom rather than by residue identity, so the result is an area and not a count of hydrophobic residues.
- **`hydrophobic_sasa` and `pyrosetta-sap` measure related but distinct things.** Hydrophobic SASA is an unweighted exposed apolar area in Å². SAP weights per-residue hydrophobicity by local solvent exposure over a neighbourhood and carries a published calibration for aggregation risk. Reach for SAP for developability filtering against established thresholds, and for hydrophobic SASA when a plain physical area is wanted, for instance as a denominator or alongside a buried-area calculation.
