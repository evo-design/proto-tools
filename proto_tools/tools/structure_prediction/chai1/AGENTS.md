# Chai-1

## Toolkit Notes

These apply to every Chai-1 tool in this toolkit (`chai1-prediction`).

- **Requires a GPU.** Chai-1 runs through a PyTorch backend and needs an NVIDIA GPU; CPU execution is not practical. `low_memory` (default `True`) streams features per sample to reduce peak GPU memory at some cost in speed.
- **Protein, ligand, and glycan only** The Chai-1 model additionally supports DNA, RNA, and covalent modifications; this toolkit currently wraps protein, ligand, and glycan prediction. Use AlphaFold3, Boltz-2, or Protenix for nucleic-acid complexes.
- **Predictions are stochastic.** Structures come from a diffusion process; set `seed` for reproducible sampling. `recycle_msa_subsample` and unseeded runs are intentionally non-deterministic.
- **Also runs on the `colabfold` backend.** It is a native port of Chai-1, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including chai-lab's own sampler, and the chains get the same MSA rows. The metrics are Chai-1's: the best sample is kept by chai-lab's `confidence_score`, rebuilt on the host with chai-lab's clash test. The port downloads its own copy of the weights and of ESM2 3B (about 5 GB on disk) on first use. `use_esm_embeddings=False`, `num_trunk_recycles=0` and a positive `recycle_msa_subsample` are refused there.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **ESM embeddings always on.** `use_esm_embeddings=False` is refused.
- **At least one trunk pass.** `num_trunk_recycles=0` is refused; chai-lab runs no trunk pass for it.
- **No per-recycle MSA subsample.** A positive `recycle_msa_subsample` is refused.
- **`low_memory` is ignored.** It only places tensors on the reference.
- **Trunk samples are seeds.** `num_trunk_samples=T` folds seeds `seed` to `seed + T - 1`, as chai-lab seeds its trunk samples. The random streams differ, so the same seed gives a different structure on each backend.
- **A paired row that is all gaps in one chain loses its pairing.** The port masks that chain's cells and moves the row below the others. chai-lab keeps it paired, with the chain's cells as gaps.
- **A glycan is sent as a ligand of bonded sugars.** chai-lab drops each bond's leaving hydroxyl; the port keeps it in the inputs but predicts no position for it.
- **Ligand-only tokens can move pTM a little.** The port marks a single-atom token's frame valid from its reference conformer, chai-lab from the predicted coordinates.
- **Confidences come rounded.** The port writes its PAE, pTM and ipTM to two decimals, so the metrics built from them agree to about 0.005.
- **Its own copy of the weights.** It does not read the reference's files. Its copy and its caches go in `colabfold/` under the toolkit's weights directory, which must be writable.

## Tools

### Chai-1 Structure Prediction (`chai1-prediction`)

- **Total length is capped at 2,048 tokens per complex** (1 per amino-acid residue, 1 per heavy atom for ligands and glycans); longer inputs are rejected.
- **`use_esm_embeddings` defaults to `True`.** Chai-1 conditions on embeddings from an ESM protein language model; they are used with or without an MSA.
- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain; set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Sampling and refinement are configurable.** `num_diffn_samples` (default `5`) independent samples are drawn per complex and the best is kept by `confidence_score`; `num_diffn_timesteps` (default `200`) sets the denoising steps and `num_trunk_recycles` (default `3`) trades accuracy for runtime.
- **Confidence is reported as pLDDT, pTM, ipTM, PAE, and a confidence score.** `avg_plddt`, the primary metric, is on a 0 to 1 scale; ipTM is meaningful only for multi-chain complexes. Set `include_pae_matrix` to attach the full per-token PAE matrix.
