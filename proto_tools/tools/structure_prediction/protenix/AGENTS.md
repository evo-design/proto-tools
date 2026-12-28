# Protenix

## Toolkit Notes

These apply to every Protenix tool in this toolkit (`protenix-prediction`).

- **Requires a GPU.** Protenix runs through a PyTorch backend and needs an NVIDIA GPU; base models are memory-intensive and slower, while mini and tiny variants run on more modest hardware. CPU execution is not practical.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded.
- **CCD reference data is provisioned by setup, not at run time.** `components.cif`, its RDKit pickle, the PDB cluster list and the obsolete-release table live in `common/` under the toolkit's weights directory. Upstream fetches them mid-prediction without verifying a digest (`runner.inference.download_inference_cache`), and the RDKit pickle is unpickled when it loads, so `setup.sh` downloads all four against pinned checksums at the paths `configs_data.py` derives from `PROTENIX_ROOT_DIR`; the runner then finds them present and fetches nothing. `ccd.COMPONENTS_FILE` and `ccd.RKDIT_MOL_PKL` resolve correctly on their own, since `ccd` binds them at import from the same config, so what breaks without provisioning is the file being absent, not the path being wrong. Code that builds a featuriser without a runner, such as the MSA parity check, sets both explicitly anyway, because upstream sets them only inside `RequestParser` and an import that beat the environment export would otherwise leave them pointing at `$HOME`.
- **First-use model downloads can be flaky.** Checkpoints (base/mini/tiny variants and the ESM weights used by the `esm`/`ism` models) are fetched on first use from a ByteDance-hosted CDN (`*.tos-cn-beijing.volces.com`). That host is often slow or unreliable from outside China: a first download may stall or drop mid-transfer with an SSL/EOF error. It is transient. Re-run the tool to resume/retry the download (each variant is cached after the first successful fetch). For large base checkpoints on a slow link, allow extra time or pre-fetch the file before running.
- **Also runs on the `colabfold` backend.** It is a native port of Protenix-v2, on NVIDIA GPUs and on Apple silicon (`mps`). A default call takes it on a Mac, where the reference does not run. On Linux the reference stays the default; set `backend="colabfold"` to use the port. Every setting means what it means on the reference: the worker passes each one to `cf-af3`, including Protenix's own sampler and MSA draw, and the chains get the same MSA rows. The port downloads its own copy of the weights on first use. It runs only `protenix-v2`, which is its default model.

## Backend Differences

Known differences of the `colabfold` backend, tracked as they are found.

- **`model_name` defaults to `protenix-v2`.** It is the one model the port runs, and the reference's default is refused there. A `model_name` you set is never replaced.
- **`protenix-v2` takes at most 2,560 tokens per complex.** Its upstream runner raises above that; the other models adjust precision for a large input instead. An explicit `model_name="protenix-v2"` is refused in `ProtenixConfig.invalid_input_reason` before backend resolution, and an unset `model_name` resolved to `protenix-v2` on `colabfold` is refused in `ProtenixConfig.incompatible_input_reason` — either way before the batch's MSA search rather than after it.
- **`chain_ptm` and `chain_pair_iptm` are AlphaFold 3's definitions.** `ptm`, `iptm` and `confidence_score` follow Protenix's.
- **Confidences come rounded.** The port writes its PAE, pTM and ipTM to two decimals, so the metrics built from them agree to about 0.005.
- **Its own copy of the weights.** It does not read the reference's files. Its copy and its caches go in `colabfold/` under the toolkit's weights directory, which must be writable.

## Tools

### Protenix Structure Prediction (`protenix-prediction`)

- **`model_name` selects the accuracy/speed trade-off.** The default `protenix_base_default_v1.0.0` is the most accurate (10 Pairformer cycles, 200 diffusion steps); the `mini` and `tiny` variants are far faster with fewer cycles and steps, and `protenix_mini_esm_v0.5.0` / `protenix_mini_ism_v0.5.0` use protein language-model embeddings for MSA-free prediction.
- **`protenix-v2` weights are gated by ByteDance on the reference backend.** They are not currently distributed publicly; if you have a copy, drop it into the resolved weights directory before selecting `model_name="protenix-v2"`. See [`notes/storage.md`](../../../../notes/storage.md) for path resolution.
- **`use_msa` defaults to `True`.** A ColabFold search generates an MSA for each protein chain. Set it `False` to fold single-sequence, or use an ESM/ISM mini variant to skip alignments entirely. Precomputed MSAs attached to the input are always used and override `use_msa=False`.
- **Diffusion sampling is controlled by `seeds` and `num_diffusion_samples`.** Protenix draws `num_diffusion_samples` (default `5`) structures per seed and keeps the best by ranking score; the total number of candidates is `len(seeds)` times `num_diffusion_samples`. Unseeded, a fresh random seed is drawn per entry of `seeds` (the listed values are ignored). Setting `seed` runs that one seed, for reproducibility. Each complex in a call shifts its seeds, so duplicate inputs never share one.
- **`num_pairformer_cycles` and `num_diffusion_steps` trade accuracy for time.** Defaults are checkpoint-aware: base and constraint variants use `10` cycles and `200` steps, while mini and tiny variants use `4` cycles and `5` steps, matching each checkpoint's native upstream schedule. Override either field to apply a custom schedule regardless of `model_name`.
- **Confidence is reported as pLDDT, pTM, ipTM, gPDE, and PAE.** `confidence_score`, the ranking score and primary metric, selects the best sample; `avg_plddt` is on a 0 to 1 scale and PAE and gPDE are in angstroms. `has_clash` flags steric clashes. Set `include_pae_matrix` to attach the full per-token PAE matrix.
- **Modified residues are supported.** Protein PTMs and DNA/RNA modifications are passed through as CCD codes, as in AlphaFold3.
