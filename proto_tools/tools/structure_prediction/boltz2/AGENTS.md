# Boltz-2

## Toolkit Notes

These apply to every Boltz-2 tool in this toolkit (`boltz2-prediction`, `boltz2-affinity`).

- **Requires a GPU.** The reference backend runs Boltz-2 in PyTorch on an NVIDIA GPU; CPU execution is not practical.
- **`boltz2-prediction` also supports the `colabfold` backend** (`cf-af3`), a native CUDA/Metal port for NVIDIA GPUs and Apple silicon (`mps`). It is the default on Apple silicon; pass `backend="colabfold"` on Linux to opt in. `boltz2-affinity` is `reference`-only. See **Backend Differences** below.
- **MSA-based and AlphaFold3-style.** Boltz-2 uses optional MSAs and a diffusion process. `subsample_msa` and unseeded runs are intentionally non-deterministic.
- **Shared model weights.** Both tools run the same bundled Boltz-2 checkpoint; the affinity head ships with it, so `boltz2-affinity` needs no extra download or environment.

## Backend Differences

Known differences when running on the `colabfold` backend:

- **No affinity head.** `boltz2-affinity` is `reference`-only.
- **Fewer metrics.** Does not report `ligand_iptm`, `protein_iptm`, or `complex_iplddt`.
- **8,192 MSA row cap per chain.** `max_msa_seqs > 8192` is rejected.
- **Zeroed MSA deletion counts.** Lowercase A3M insertion counts are ignored (our generated MSA rows carry none, so this has no current effect).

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
