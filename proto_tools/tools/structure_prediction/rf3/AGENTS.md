# RoseTTAFold3 (RF3)

## Toolkit Notes

These apply to every RF3 tool in this toolkit (`rf3-prediction`).

- **Requires a GPU.** RF3 runs through a PyTorch backend and needs an NVIDIA GPU. CPU execution is not practical.
- **Open weights.** The RF3 checkpoint is downloaded automatically from the IPD file server during environment setup and lands in the proto-tools weights cache. No request form or token is required.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded. The wrapper advances the seed per complex within a batch so duplicate inputs in one call still diversify.
- **Also runs on the `colabfold` backend.** It is a native port of RF3, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including RF3's own sampler and MSA draw, and the chains get the same MSA rows. The metrics are RF3's, rebuilt from the port's PAE and PDE matrices, and the best sample is kept by RF3's `ranking_score`. The port downloads its own copy of the weights on first use. `cyclic_chains` is refused there.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **No cyclic chains.** A non-empty `cyclic_chains` is refused.
- **At least two noise levels.** `num_steps=1` is refused.
- **B-factors hold pLDDT on 0 to 100.** The reference writes 0 to 1. Each structure's `b_factor_type` says which, and `avg_plddt` and `chain_ptm` are on 0 to 1 on both.
- **No pairing by `TaxID=`.** The reference pairs rows across chains when their A3M headers share a `TaxID=` value. The port pairs none. Rows from our own search carry no `TaxID=`, so they are unpaired on both.
- **`has_clash` is AlphaFold 3's test.** RF3 counts close atom pairs between each pair of polymer chains; the port flags a chain with too many clashing atoms. `ranking_score` uses whichever the backend reports.
- **The query row is not forced into a pass's MSA draw.** RF3 always keeps it; the port draws it like any other row. It matters only for a pool deeper than 1,024 rows.
- **Confidences come rounded.** The port writes its PAE, PDE, pTM and ipTM to two decimals, so the metrics built from them agree to about 0.005.
- **Its own copy of the weights.** It does not read the reference's files. Its copy and its caches go in `colabfold/` under the toolkit's weights directory, which must be writable.

## Tools

### RoseTTAFold3 Prediction (`rf3-prediction`)

- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain. Set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Diffusion samples are ranked by `ranking_score`.** `diffusion_batch_size` (default `5`) independent samples are drawn per complex. The best by `ranking_score = 0.8*iptm + 0.2*ptm - 100*has_clash` is returned, with `num_steps` (default `50`) controlling the denoising step count.
- **`n_recycles` (default `10`) trades accuracy for time.** More recycling iterations refine the prediction at higher runtime. Leave the upstream default of `10` unless you have a specific reason to lower it.
- **Cyclic chains.** Mark chains as cyclic (head-to-tail) with `cyclic_chains=["A", ...]`.
- **No template or conformer conditioning.** RF3 can condition on input coordinates (templates, holo ligand conformers), but this wrapper accepts only sequences, SMILES, and CCD codes (no coordinate input), so those upstream options are not exposed.
- **No per-token PAE matrix.** Unlike Boltz-2 and AlphaFold3, RF3 emits only chain-pair PAE aggregates (`avg_pae`, `chain_pair_pae`, `chain_pair_pae_min`) and a separate `pde` (predicted distance error). The inherited `include_pae_matrix` toggle is rejected by `RF3Config`.
- **Multi-modal inputs.** Protein, DNA, RNA, and ligand entities are supported.
