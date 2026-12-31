# Germinal

## Toolkit Notes

These apply to every Germinal tool in this toolkit (`germinal-design`).

- **Requires a GPU and can run for a long time.** An NVIDIA GPU with at least 40 GB of GPU memory is required (at least 80 GB for scFv mode or targets longer than 250 residues); running on CPU is not supported. A full run with default settings takes hours to days, so reduce `max_trajectories` when testing.
- **Structure-validation model setup varies.** `structure_model="chai"` needs no manual setup. `"af3"` requires AlphaFold3 weights that you must request and install yourself (access is restricted; request it through DeepMind's form) along with a container image. `"protenix"` requires a separate Protenix environment.
- **Bundled dependencies carry their own licenses.** The pipeline requires PyRosetta (academic, non-profit, and government use is governed by the University of Washington CoMotion license; commercial use requires a separate license; redistribution is not permitted; consult the current [PyRosetta licensing page](https://www.pyrosetta.org/home/licensing-pyrosetta) for terms and availability) and IgLM (academic, non-commercial use only); Chai-1 is Apache-2.0 and AbLang2 is BSD-3-Clause. See the License note above and the linked terms.
- **One campaign per call.** Each call is a single complete run against one target. To screen several targets, call the tool once per target (for example, in a loop) rather than expecting one call to process multiple targets at once.

## Tools

### Germinal Antibody Design (`germinal-design`)

- **`design_type` selects the run preset.** `"vhh"` (single-domain nanobody, the default) or `"scfv"`; each loads the upstream preset with different filter thresholds, so leave the `*_threshold` fields set to `None` to let the correct preset apply.
- **Reduce `max_trajectories` when testing.** The upstream default of `10000` corresponds to a run that takes hours to days; use a small value while testing, and set `max_passing_designs` below `max_trajectories` to stop early once enough designs pass the filters.
- **`structure_model` selects the structure-validation model.** Validation uses a model independent of the hallucination step. The published filter thresholds were calibrated against AlphaFold3, so acceptance rates may differ under the `"chai"` default and the `*_threshold` fields may need adjusting to match the reported rates.
- **`germinal_overrides` passes additional settings to the underlying pipeline.** Any upstream configuration option that is not exposed as a dedicated field can be supplied here as a `<key>=<value>` pair.
