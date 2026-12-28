# FreeBindCraft

## Toolkit Notes

These apply to the FreeBindCraft tool in this toolkit (`freebindcraft-design`).

- **The pipeline runs on a single GPU per trajectory and benefits from 32 to 80 GB of GPU memory.** AlphaFold2 multimer dominates the memory footprint and scales with the combined target plus binder length. To parallelise across multiple GPUs, run multiple instances of `freebindcraft-design` concurrently through a `ToolPool`.
- **OpenMM relaxation is GPU-accelerated and runs noticeably faster than PyRosetta's CPU-bound FastRelax**, so a FreeBindCraft trajectory typically completes faster than the equivalent BindCraft trajectory.
- **The first run downloads approximately 5.5 GB of AlphaFold2 weights together with the ColabDesign and FreeBindCraft repositories.** Subsequent runs reuse the cached weights, which are shared with the proto-tools `alphafold2` toolkit.

## Tools

### FreeBindCraft Binder Design (`freebindcraft-design`)

- **Provide a hotspot residue list when targeting a defined epitope.** Set `target_hotspot_residues` to a comma-separated list of 1-indexed residue positions on the target structure, with ranges supported (for example `"1-10,56,78"`). Without hotspots the binder may land anywhere on the target surface.
- **`binder_lengths` defaults to `(65, 150)` residues, matching the upstream default.** Binders below approximately 50 residues are effectively peptides and the AlphaFold2 multimer signal weakens; binders above approximately 200 residues introduce significant GPU memory and runtime costs.
- **`weights_helicity` controls the helix bias during hallucination.** The default of `-0.3` is a mild anti-helix bias because AlphaFold2 tends to over-produce alpha-helical bundles. Set a positive value to encourage helices, or set `random_helicity=True` to randomise the sign per trajectory.
- **`optimise_beta=True` (the default) adds extra hallucination iterations and AlphaFold2 recycles when a trajectory looks beta-heavy.** Keep this enabled for any target that may favour beta-strand interfaces, such as immunoglobulin folds.
- **`filter_overrides` lets you relax or tighten individual filter thresholds.** Pass a dict keyed by upstream metric name (such as `"Average_i_pTM"`) and valued as a filter dict (`{"threshold": 0.45, "higher": True}`). Lower the interface pTM or shape complementarity threshold first if zero designs are accepted on a hard target. Note that filters on PyRosetta-only metrics (`Average_dG`, H-bond counts, `Average_PackStat`) pass trivially against placeholder values, so design selection is driven by the AlphaFold2 confidence, shape-complementarity, SASA, and clash metrics.
- **Production runs use `number_of_final_designs=100` and `max_trajectories=False`.** For a smoke test, set both to `1` together with reduced iteration counts (for example `soft_iterations=10`, `temporary_iterations=5`, `hard_iterations=2`, `greedy_iterations=2`).
- **The output is iterable.** Iterating directly over the returned `FreeBindCraftOutput` yields each accepted `FreeBindCraftDesign` in turn, and `len(result)` returns the number of accepted designs.
- **Complementary tools cover adjacent design tasks.** Reach for `proteinmpnn-sample` when an existing target-bound binder backbone only needs sequence redesign, `rfdiffusion3-design` when only a backbone is required without an accompanying sequence, and `bindcraft-design` (the PyRosetta variant) when Rosetta interface energetics are required for academic, non-commercial use.
