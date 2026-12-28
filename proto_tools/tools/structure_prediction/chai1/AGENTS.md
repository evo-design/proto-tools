# Chai-1

## Toolkit Notes

These apply to every Chai-1 tool in this toolkit (`chai1-prediction`).

- **Requires a GPU.** Chai-1 runs through a PyTorch backend and needs an NVIDIA GPU; CPU execution is not practical. `low_memory` (default `True`) streams features per sample to reduce peak GPU memory at some cost in speed.
- **Protein, ligand, and glycan only** The Chai-1 model additionally supports DNA, RNA, and covalent modifications; this toolkit currently wraps protein, ligand, and glycan prediction. Use AlphaFold3, Boltz-2, or Protenix for nucleic-acid complexes.
- **Predictions are stochastic.** Structures come from a diffusion process; set `seed` for reproducible sampling. `recycle_msa_subsample` and unseeded runs are intentionally non-deterministic.
- **Also supports the `colabfold` backend** (`cf-af3`), a native CUDA/Metal port for NVIDIA GPUs and Apple silicon (`mps`). It is the default on Apple silicon; pass `backend="colabfold"` on Linux to opt in. On first use it downloads its own copy of the weights and ESM2 3B (~5 GB). The host recomputes `chai-lab`'s `confidence_score` and clash check so sample ranking matches `reference`. See **Backend Differences** below.

## Backend Differences

Known differences when running on the `colabfold` backend:

- **Unsupported settings.** `use_esm_embeddings=False`, `num_trunk_recycles=0`, and positive `recycle_msa_subsample` are rejected. `low_memory` is ignored (reference-only memory layout).
- **Trunk samples map to seeds.** `num_trunk_samples=T` runs seeds `seed..seed+T-1`; because the random streams differ, the same seed produces different structures across backends.
- **All-gap paired MSA rows lose pairing.** Rows that are all gaps in one chain are masked and moved below paired rows (whereas `chai-lab` keeps them paired with gap cells).
- **Glycan leaving hydroxyls.** Glycans are passed as bonded-sugar ligands; `cf-af3` keeps leaving hydroxyls in the input without predicting coordinates for them, whereas `chai-lab` drops them.
- **Single-atom ligand frames.** Single-atom token validity comes from the reference conformer on `colabfold` vs. predicted coordinates on `chai-lab`, which can slightly shift pTM.
- **Rounded confidences.** PAE, pTM, and ipTM are written to two decimal places (~0.005 metric agreement).
- **Separate weight cache.** Stores its own weights and caches in `colabfold/` under the toolkit's weights directory (must be writable).

## Tools

### Chai-1 Structure Prediction (`chai1-prediction`)

- **Total length is capped at 2,048 tokens per complex** (1 per amino-acid residue, 1 per heavy atom for ligands and glycans); longer inputs are rejected.
- **`use_esm_embeddings` defaults to `True`.** Chai-1 conditions on embeddings from an ESM protein language model; they are used with or without an MSA.
- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain; set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Sampling and refinement are configurable.** `num_diffn_samples` (default `5`) independent samples are drawn per complex and the best is kept by `confidence_score`; `num_diffn_timesteps` (default `200`) sets the denoising steps and `num_trunk_recycles` (default `3`) trades accuracy for runtime.
- **Confidence is reported as pLDDT, pTM, ipTM, PAE, and a confidence score.** `avg_plddt`, the primary metric, is on a 0 to 1 scale; ipTM is meaningful only for multi-chain complexes. Set `include_pae_matrix` to attach the full per-token PAE matrix.
