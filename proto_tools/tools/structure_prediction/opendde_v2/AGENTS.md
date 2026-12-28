# OpenDDE-v2

## Toolkit Notes

These apply to every OpenDDE-v2 tool in this toolkit (`opendde-v2-prediction`).

- **Hosted serving needs an agreement with Aureka.** Local research, internal use, and drug development with the `opendde_v2` weights are free, but serving predictions to anyone outside your organization (an API, website, agent, workflow, or commissioned research, even free of charge) requires a prior signed written agreement with Aureka under Section 3 of the [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md). For the Apache-2.0 v1 checkpoints, use the `opendde` toolkit (`opendde-prediction`).
- **Requires a GPU.** OpenDDE runs through a PyTorch backend and needs an NVIDIA GPU; CPU execution is not practical for a 1B-parameter model.
- **The model stays loaded between predictions.** The worker builds OpenDDE's inference runner once and reuses it for every complex and call; it reloads only when the checkpoint, a sampling setting (`num_samples`, `num_steps`, `num_cycles`) or the device changes.
- **Triangle kernels use cuEquivariance; OpenDDE-Kernel is not installed.** On Linux x86_64 the environment installs cuEquivariance 0.13 CUDA 12 builds, which OpenDDE's triangle attention and multiplication pick up automatically. The optional [OpenDDE-Kernel](https://github.com/aurekaresearch/OpenDDE-Kernel) acceleration targets CUDA 13 and is not included, so inference runs the standard OpenDDE path.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded.
- **Also runs on the `colabfold` backend.** It is a native port of OpenDDE-v2, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including OpenDDE's own sampler and MSA draw, and the chains get the same MSA rows. The port downloads its own copy of the weights on first use. It runs the `opendde_v2` weights only.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **One checkpoint.** Only `opendde_v2` runs; `opendde_v2_co` and a custom checkpoint path are refused.
- **Its own copy of the weights.** It does not read the reference's files. Its copy and its caches go in `colabfold/` under the toolkit's weights directory, which must be writable.

## Tools

### OpenDDE-v2 Structure Prediction (`opendde-v2-prediction`)

- **`model_checkpoint` selects the weights.** Pass a bundled model name, `opendde_v2` (default, general-purpose) or `opendde_v2_co` (design-optimized), both downloaded into `PROTO_MODEL_CACHE` when the environment is built and checked against upstream SHA-256 digests; or pass a path to a custom OpenDDE-v2 `.pt` checkpoint. A local path runs only on a local device.
- **`use_msa` defaults to `True`.** An MMseqs2 homology search generates an MSA for each protein chain; set it `False` to fold single-sequence, or attach precomputed MSAs to the input, which always take precedence. proto-tools gives every protein chain an MSA file (query-only when it has no hits), so OpenDDE does not query an MSA server. Keep MSAs on where possible: OpenDDE-v2's confidence drops more than v1's without them (human insulin folds at ipTM 0.80 with MSAs and 0.18 single-sequence).
- **`num_samples` draws independent diffusion samples.** OpenDDE draws `num_samples` (default `1`) structures per complex and keeps the best by ranking score, so raising it explores more candidate conformations at proportional cost. Predictions are stochastic; set `seed` for reproducibility, which runs OpenDDE with deterministic GPU algorithms.
- **`num_steps` and `num_cycles` trade accuracy for time.** `num_steps` (default `200`) sets the number of diffusion denoising steps and `num_cycles` (default `10`) sets the recycling iterations; upstream reports that 25 steps is usually sufficient for strong accuracy at much lower cost, while 200 is more stable on challenging targets.
- **Confidence is reported as pLDDT, pTM, ipTM, gPDE, and a ranking score.** `avg_plddt` (0 to 100) is the primary per-structure quality metric; `iptm` is 0.0 for single-chain inputs, and `gpde` is in angstroms. The structure's B-factors always carry per-atom pLDDT (0 to 100), so `Structure.per_residue_plddt` works like other predictors. Set `include_pae_matrix=True` to also attach the per-token PAE matrix (`pae`) and its mean (`avg_pae`), both in angstroms.
- **Constraint conditioning and design are not exposed.** The wrapper folds plain complexes: v2's native `distance_constraint` conditioning, masked backbone design with `X` positions, and Training-Free Guidance (TFG) constraints are not available through this tool, nor are OpenDDE's template and RNA MSA search pipelines (they need search databases and binaries setup does not install), so `opendde_v2_co` is used here for folding only.
