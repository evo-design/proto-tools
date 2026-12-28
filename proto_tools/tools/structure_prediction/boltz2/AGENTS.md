# Boltz-2

## Toolkit Notes

These apply to every Boltz-2 tool in this toolkit (`boltz2-prediction`, `boltz2-affinity`).

- **Requires a GPU.** The reference backend runs Boltz-2 in PyTorch on an NVIDIA GPU; CPU execution is not practical.
- **`boltz2-prediction` also runs on the `colabfold` backend.** It is a native port of Boltz-2, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including Boltz-2's own sampler, and the chains get the same MSA rows, apart from the differences listed below. It reads at most 8,192 rows of a chain's alignment, so it refuses a `max_msa_seqs` above that. It reports no `ligand_iptm`, `protein_iptm` or `complex_iplddt`. `boltz2-affinity` runs on the reference backend only.
- **MSA-based and AlphaFold3-style.** Boltz-2 uses optional MSAs and a diffusion process. `subsample_msa` and unseeded runs are intentionally non-deterministic.
- **Shared model weights.** Both tools run the same bundled Boltz-2 checkpoint; the affinity head ships with it, so `boltz2-affinity` needs no extra download or environment.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **No affinity head.** `boltz2-affinity` is reference-only.
- **Fewer metrics.** No `ligand_iptm`, `protein_iptm` or `complex_iplddt`.
- **At most 8,192 MSA rows a chain.** `max_msa_seqs` above that is refused.
- **MSA deletion counts are zeroed.** The port drops the insertion counts Boltz-2 reads from lowercase A3M columns. Our MSA rows carry none, so nothing is lost today.

## Tools

### Boltz-2 Structure Prediction (`boltz2-prediction`)

- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain; set it `False` for single-sequence prediction, or attach precomputed MSAs to the input. Protein chains with no detectable homologs fall back to an empty MSA.
- **Structures come from a diffusion process.** `diffusion_samples` (default `1`) independent samples are drawn per complex and the best is kept by `confidence_score`; `sampling_steps` (default `200`) sets the number of denoising steps and `step_scale` (default `1.5`) trades accuracy for sample diversity, where lower values are more diverse.
- **`recycling_steps` (default `3`) trades accuracy for time.** More recycling iterations refine the prediction but increase runtime.
- **Confidence is reported as a complex pLDDT, pTM, ipTM, and PAE.** `confidence_score`, the primary metric, is `iptm` for multi-chain complexes and `ptm` for a single chain; `complex_plddt` is on a 0 to 1 scale and PAE is in angstroms (0 to about 32). Set `include_pae_matrix` to attach the full per-token PAE matrix.
- **Multi-modal inputs.** Protein, DNA, RNA, and ligand entities are supported; chain modifications are not.

### Boltz-2 Affinity (`boltz2-affinity`)

- **`affinity_pred_value` is on a log10-IC50 (μM) scale.** Values below `0` (sub-μM IC50) indicate strong binders; positive values indicate weaker binding. `affinity_probability_binary` is an independent binder probability and can stay high even when the IC50 estimate is uncertain.
- **One binder ligand per complex.** The binder is auto-detected when a complex has exactly one ligand; set `binder_chain` to name it when a complex has several. `binder_chain` is per-complex: pass one value (e.g. `["B"]`) to apply it to every complex, or one per complex (e.g. `["B", None]`, where `None` auto-detects). The binder must be a ligand chain with at most 128 heavy atoms.
- **Structure-side and affinity-side settings are independent.** `recycling_steps`, `sampling_steps`, `diffusion_samples`, and MSA settings control the structure pass that runs first; `sampling_steps_affinity` (default `200`) and `diffusion_samples_affinity` (default `5`) control the affinity pass. Set `affinity_mw_correction` to apply Boltz-2's molecular-weight correction to the affinity value head.
- **Stochastic predictions.** The diffusion-based affinity head is stochastic; set `seed` for reproducibility.
