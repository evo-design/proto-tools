# Chai-1

## Toolkit Notes

These apply to every Chai-1 tool in this toolkit (`chai1-prediction`).

- **Requires a GPU.** Chai-1 runs through a PyTorch backend and needs an NVIDIA GPU; CPU execution is not practical. `low_memory` (default `True`) streams features per sample to reduce peak GPU memory at some cost in speed.
- **Protein, ligand, and glycan only** The Chai-1 model additionally supports DNA, RNA, and covalent modifications; this toolkit currently wraps protein, ligand, and glycan prediction. Use AlphaFold3, Boltz-2, or Protenix for nucleic-acid complexes.
- **Predictions are stochastic.** Structures come from a diffusion process; set `seed` for reproducible sampling. `recycle_msa_subsample` and unseeded runs are intentionally non-deterministic.

## Tools

### Chai-1 Structure Prediction (`chai1-prediction`)

- **Total length is capped at 2,048 tokens per complex** (1 per amino-acid residue, 1 per heavy atom for ligands and glycans); longer inputs are rejected.
- **`use_esm_embeddings` defaults to `True`.** Chai-1 conditions on embeddings from an ESM protein language model; they are used with or without an MSA.
- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain; set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Sampling and refinement are configurable.** `num_diffn_samples` (default `5`) independent samples are drawn per complex and the best is kept by `confidence_score`; `num_diffn_timesteps` (default `200`) sets the denoising steps and `num_trunk_recycles` (default `3`) trades accuracy for runtime.
- **Confidence is reported as pLDDT, pTM, ipTM, PAE, and a confidence score.** `avg_plddt`, the primary metric, is on a 0 to 1 scale; ipTM is meaningful only for multi-chain complexes. Set `include_pae_matrix` to attach the full per-token PAE matrix.
