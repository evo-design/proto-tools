# Protenix

## Toolkit Notes

These apply to every Protenix tool in this toolkit (`protenix-prediction`).

- **Requires a GPU.** Protenix runs through a PyTorch backend and needs an NVIDIA GPU; base models are memory-intensive and slower, while mini and tiny variants run on more modest hardware. CPU execution is not practical.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded.
- **CCD reference data is provisioned at setup time.** `setup.sh` downloads `components.cif`, its RDKit pickle, the PDB cluster list, and the obsolete-release table with pinned checksums into `common/` under the toolkit's weights directory (avoiding upstream's unverified mid-run download and pickle load). Direct featurizer scripts outside a runner should still export `ccd.COMPONENTS_FILE` and `ccd.RKDIT_MOL_PKL` explicitly so upstream doesn't fall back to `$HOME`.
- **First-use model downloads can be flaky.** Checkpoints (base/mini/tiny variants and the ESM weights used by the `esm`/`ism` models) are fetched on first use from a ByteDance-hosted CDN (`*.tos-cn-beijing.volces.com`). That host is often slow or unreliable from outside China: a first download may stall or drop mid-transfer with an SSL/EOF error. It is transient. Re-run the tool to resume/retry the download (each variant is cached after the first successful fetch). For large base checkpoints on a slow link, allow extra time or pre-fetch the file before running.
- **Also supports the `colabfold` backend** (`cf-af3`), a native CUDA/Metal port of Protenix-v2 for NVIDIA GPUs and Apple silicon (`mps`). It is the default on Apple silicon; pass `backend="colabfold"` on Linux to opt in. On first use it downloads its own copy of the `protenix-v2` weights. See **Backend Differences** below.

## Backend Differences

Known differences when running on the `colabfold` backend:

- **`model_name` defaults to `protenix-v2`.** This is the only model `colabfold` supports (`reference` defaults are rejected, while explicit caller values are never silently replaced).
- **`protenix-v2` 2,560-token cap.** Complexes over 2,560 tokens are rejected before MSA search—universally via `invalid_input_reason` when `model_name="protenix-v2"` is explicit, or via `incompatible_input_reason` when `colabfold` selects it as the `PerBackend` default.
- **AlphaFold 3 chain metrics.** `chain_ptm` and `chain_pair_iptm` follow AlphaFold 3's definitions (`ptm`, `iptm`, and `confidence_score` match Protenix).
- **Rounded confidences.** PAE, pTM, and ipTM are written to two decimal places (~0.005 metric agreement).
- **Separate weight cache.** Stores its own weights and caches in `colabfold/` under the toolkit's weights directory (must be writable).

## Tools

### Protenix Structure Prediction (`protenix-prediction`)

- **`model_name` selects the accuracy/speed trade-off.** The default `protenix_base_default_v1.0.0` is the most accurate (10 Pairformer cycles, 200 diffusion steps); the `mini` and `tiny` variants are far faster with fewer cycles and steps, and `protenix_mini_esm_v0.5.0` / `protenix_mini_ism_v0.5.0` use protein language-model embeddings for MSA-free prediction.
- **`protenix-v2` weights are gated by ByteDance on the reference backend.** They are not currently distributed publicly; if you have a copy, drop it into the resolved weights directory before selecting `model_name="protenix-v2"`. See [`notes/storage.md`](../../../../notes/storage.md) for path resolution.
- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain. Set it `False` to fold single-sequence, or use an ESM/ISM mini variant to skip alignments entirely. Precomputed MSAs attached to the input are always used and override `use_msa=False`.
- **Diffusion sampling is controlled by `seeds` and `num_diffusion_samples`.** Protenix draws `num_diffusion_samples` (default `5`) structures per seed and keeps the best by ranking score; the total number of candidates is `len(seeds)` times `num_diffusion_samples`. Unseeded, a fresh random seed is drawn per entry of `seeds` (the listed values are ignored). Setting `seed` runs that one seed, for reproducibility. Each complex in a call shifts its seeds, so duplicate inputs never share one.
- **`num_pairformer_cycles` and `num_diffusion_steps` trade accuracy for time.** Defaults are checkpoint-aware: base and constraint variants use `10` cycles and `200` steps, while mini and tiny variants use `4` cycles and `5` steps, matching each checkpoint's native upstream schedule. Override either field to apply a custom schedule regardless of `model_name`.
- **Confidence is reported as pLDDT, pTM, ipTM, gPDE, and PAE.** `confidence_score`, the ranking score and primary metric, selects the best sample; `avg_plddt` is on a 0 to 1 scale and PAE and gPDE are in angstroms. `has_clash` flags steric clashes. Set `include_pae_matrix` to attach the full per-token PAE matrix.
- **Modified residues are supported.** Protein PTMs and DNA/RNA modifications are passed through as CCD codes, as in AlphaFold3.
