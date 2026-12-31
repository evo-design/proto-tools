# BioEmu

## Toolkit Notes

- **A multiple sequence alignment is always required.** Each sequence is searched against the ColabFold MMseqs2 server during preprocessing to build its alignment, unless an alignment is supplied directly on the input, so network access is needed when alignments are not provided.
- **Sampling is stochastic and seeded.** Results depend on the configured seed, so repeating a run with the same seed reproduces the ensemble while changing it explores new conformations.
- **Output is backbone only and runs on GPU.** The model returns backbone coordinates without side chains and requires a CUDA GPU, since diffusion sampling is impractical on CPU.

## Tools

### Conformational Ensemble Sampling (`bioemu-sample`)

- **The input must be a single-chain monomer of standard amino acids.** Multi-chain complexes, non-protein chains, and non-standard residues are rejected, and sequences beyond roughly 500 residues raise a warning because quality and cost both degrade with length.
- **`num_samples` sets the size of the ensemble.** A few tens of samples give a quick read on conformational diversity, while several hundred or more give the coverage needed to estimate state populations or free-energy differences.
- **`filter_samples` removes unphysical structures.** Leaving it enabled drops samples with steric clashes or broken chain geometry, so the returned ensemble may hold fewer structures than `num_samples` requested. Disabling it returns the raw samples for inspection.
- **`model_name` selects the checkpoint.** The default `bioemu-v1.1` matches the published Science paper. `bioemu-v1.2` is trained on additional molecular dynamics and folding free-energy data and is preferable when folding-state thermodynamics matter, while `bioemu-v1.0` reproduces the earlier preprint.
- **`denoiser_config` enables physical steering.** Pointing it at a steering configuration biases sampling toward more physically plausible structures and overrides `denoiser_type`, which otherwise selects the deterministic `dpm` or stochastic `heun` sampler.
