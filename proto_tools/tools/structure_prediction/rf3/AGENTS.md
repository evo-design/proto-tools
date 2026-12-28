# RoseTTAFold3 (RF3)

## Toolkit Notes

These apply to every RF3 tool in this toolkit (`rf3-prediction`).

- **Requires a GPU.** RF3 runs through a PyTorch backend and needs an NVIDIA GPU. CPU execution is not practical.
- **Open weights.** The RF3 checkpoint is downloaded automatically from the IPD file server during environment setup and lands in the proto-tools weights cache. No request form or token is required.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded. The wrapper advances the seed per complex within a batch so duplicate inputs in one call still diversify.

## Tools

### RoseTTAFold3 Prediction (`rf3-prediction`)

- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain. Set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Diffusion samples are ranked by `ranking_score`.** `diffusion_batch_size` (default `5`) independent samples are drawn per complex. The best by `ranking_score = 0.8*iptm + 0.2*ptm - 100*has_clash` is returned, with `num_steps` (default `50`) controlling the denoising step count.
- **`n_recycles` (default `10`) trades accuracy for time.** More recycling iterations refine the prediction at higher runtime. Leave the upstream default of `10` unless you have a specific reason to lower it.
- **Cyclic chains.** Mark chains as cyclic (head-to-tail) with `cyclic_chains=["A", ...]`.
- **No template or conformer conditioning.** RF3 can condition on input coordinates (templates, holo ligand conformers), but this wrapper accepts only sequences, SMILES, and CCD codes (no coordinate input), so those upstream options are not exposed.
- **No per-token PAE matrix.** Unlike Boltz-2 and AlphaFold3, RF3 emits only chain-pair PAE aggregates (`avg_pae`, `chain_pair_pae`, `chain_pair_pae_min`) and a separate `pde` (predicted distance error). The inherited `include_pae_matrix` toggle is rejected by `RF3Config`.
- **Multi-modal inputs.** Protein, DNA, RNA, and ligand entities are supported.
