# Mol-1

## Toolkit Notes

These apply to every Mol-1 tool in this toolkit (`mol1-prediction`).

- **Managed environment and assets.** First inference builds an isolated environment and downloads the bundled `mol-1-base` checkpoint plus common reference data, about 2.5 GB compressed in total. Downloads use the managed model cache (`PROTO_MODEL_CACHE`, or `PROTO_MOL1_WEIGHTS_DIR` for this toolkit); extracted files and the environment require additional disk space. Pass a custom checkpoint path through `model_checkpoint` when running on a host that has that file. Checkpoint contents are not hashed into the result-cache key, and persistent workers keep loaded weights. Use a new checkpoint path after changing weights.
- **NVIDIA GPUs are preferred.** Memory depends strongly on token count and chunking. This wrapper accepts CPU and CUDA devices; CPU execution has not been validated here.
- **Prediction-only scope.** This wrapper disables templates and RNA MSA search, so nucleic-acid chains use their supplied sequences. Upstream constraint-guided modeling and fine-tuning are outside this toolkit's exposed API.
- **License scope.** The repository declares Apache-2.0 for its code; no separate checkpoint license is stated in the upstream materials. Reference data retain their publishers' terms, and third-party components retain their own notices. Consult the upstream [third-party notices](https://github.com/molence/Mol-1/blob/main/THIRD_PARTY_NOTICES.md) before redistributing those assets.
- **Also runs on the `colabfold` backend.** It is a native port of Mol-1, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including Mol-1's own sampler and MSA draw, and the chains get the same MSA rows. The port downloads its own copy of the weights on first use. It runs the `mol-1-base` weights only, at its own precision, so it refuses a `dtype` other than the default. `chunk_size` and `sample_diffusion_chunk_size` only shape the reference's memory use, so the port ignores them.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **One checkpoint.** Only `mol-1-base` runs; a custom checkpoint path is refused.
- **Its own precision.** `dtype="fp32"` and `dtype="fp16"` are refused.
- **No chunking settings.** `chunk_size` and `sample_diffusion_chunk_size` are ignored; they change memory use on the reference, not results.
- **No deterministic mode.** An explicit `seed` fixes the sampling seed but turns on no deterministic GPU operations.
- **Its own copy of the weights.** It does not read the reference's files. Its copy and its caches go in `colabfold/` under the toolkit's weights directory, which must be writable.

## Tools

### Mol-1 Structure Prediction (`mol1-prediction`)

- **`num_samples=5` returns the best candidate.** Five diffusion samples are generated per complex and the structure with the highest `ranking_score` is retained. Increasing this count explores more candidates and increases runtime; the other samples are discarded.
- **`use_msa=True` generates protein alignments.** Protein MSAs are obtained with MMseqs2 and require access to the configured search service or database. Supplied `msas` take precedence, including when `use_msa=False`; supply one bundle per complex. Set `use_msa=False` without supplied alignments for single-sequence prediction.
- **`num_cycles=20` and `num_steps=200` control refinement.** Cycles recycle the model trunk; steps control diffusion denoising. Both increase runtime when raised.
- **Set `seed` for reproducibility.** The proto-tools default `seed=None` draws a fresh random seed; the upstream CLI defaults to `101`. An explicit seed also enables upstream deterministic CUDA operations to repeat a run in the same execution environment, which can be slower than unseeded inference.
- **`chunk_size=1024` controls memory use.** Smaller chunks can reduce peak memory at additional runtime cost. `sample_diffusion_chunk_size=1` denoises candidates sequentially; raising it processes more samples together and can require more memory. `dtype="bf16"` is the default CUDA precision.
- **Confidence scales differ.** `avg_plddt` is on a 0–100 scale; `chain_plddt` is on a 0–1 scale. `ptm` and `iptm` are on a 0–1 scale, with `iptm=0` for a single chain. `gpde` is in angstroms; `has_clash` flags severe inter-polymer clashes. The primary metric, `ranking_score`, includes a clash penalty.
- **`include_pae_matrix=True` adds token-level uncertainty.** It attaches `pae` and `avg_pae` in angstroms for the selected structure. Ligands and modified residues can use multiple tokens, so this matrix need not have one row per residue; its storage grows quadratically with token count.
