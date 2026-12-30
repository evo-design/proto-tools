# RoseTTAFold3 (RF3)

## Toolkit Notes

These apply to every RF3 tool in this toolkit (`rf3-prediction`).

- **Requires a GPU.** RF3 runs through a PyTorch backend and needs an NVIDIA GPU. CPU execution is not practical.
- **Open weights.** The RF3 checkpoint is downloaded automatically from the IPD file server during environment setup and lands in the proto-tools weights cache. No request form or token is required.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded. The wrapper advances the seed per complex within a batch so duplicate inputs in one call still diversify.
- **Also supports the `colabfold` backend** (`cf-af3`), a native CUDA/Metal port for NVIDIA GPUs and Apple silicon (`mps`). It is the default on Apple silicon; pass `backend="colabfold"` on Linux to opt in. On first use it downloads its own copy of the weights. The host recomputes RF3's metrics and `ranking_score` from the port's PAE/PDE matrices. See **Backend Differences** below.

## Backend Differences

Known differences when running on the `colabfold` backend:

- **Unsupported settings.** Non-empty `cyclic_chains` and `num_steps=1` are rejected on both builds. The Metal build folds no head-to-tail cyclic chains at all; the CUDA build gained them in colabfold-binaries 0.3.4, but this wrapper does not expose them yet, so the rejection still covers both.
- **B-factor scale.** Writes pLDDT on a 0–100 scale (`reference` uses 0–1); `b_factor_type` records which scale is used, and `avg_plddt` / `chain_plddt` stay 0–1 on both.
- **No `TaxID=` pairing.** Does not pair MSA rows by `TaxID=` header (our generated MSAs carry no `TaxID=`, so both backends treat them as unpaired).
- **Clash test and pTM differ by build.** On CUDA, from colabfold-binaries 0.3.4, `has_clash` is RF3's own clashing-chain test and `ptm` is taken over all tokens rather than framed ones, both as RF3's code writes them, so these match `reference` more closely than before and moved at 0.3.4. On Metal, `has_clash` is still AlphaFold 3's per-chain clash check rather than RF3's inter-chain atom-pair count. `ranking_score` uses whichever the backend reports.
- **Query row not pinned in MSA subsampling.** For pools deeper than 1,024 rows, the query row is sampled normally instead of being pinned in every pass.
- **Rounded confidences.** PAE, PDE, pTM, and ipTM are written to two decimal places (~0.005 metric agreement).
- **Separate weight cache.** Stores its own weights and caches in `colabfold/` under the toolkit's weights directory (must be writable).

## Tools

### RoseTTAFold3 Prediction (`rf3-prediction`)

- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain. Set it `False` for single-sequence prediction, or attach precomputed MSAs to the input.
- **Diffusion samples are ranked by `ranking_score`.** `diffusion_batch_size` (default `5`) independent samples are drawn per complex. The best by `ranking_score = 0.8*iptm + 0.2*ptm - 100*has_clash` is returned, with `num_steps` (default `50`) controlling the denoising step count.
- **`n_recycles` (default `10`) trades accuracy for time.** More recycling iterations refine the prediction at higher runtime. Leave the upstream default of `10` unless you have a specific reason to lower it.
- **Cyclic chains.** Mark chains as cyclic (head-to-tail) with `cyclic_chains=["A", ...]`.
- **No template or conformer conditioning.** RF3 can condition on input coordinates (templates, holo ligand conformers), but this wrapper accepts only sequences, SMILES, and CCD codes (no coordinate input), so those upstream options are not exposed.
- **No per-token PAE matrix.** Unlike Boltz-2 and AlphaFold3, RF3 emits only chain-pair PAE aggregates (`avg_pae`, `chain_pair_pae`, `chain_pair_pae_min`) and a separate `pde` (predicted distance error). The inherited `include_pae_matrix` toggle is rejected by `RF3Config`.
- **Multi-modal inputs.** Protein, DNA, RNA, and ligand entities are supported.
