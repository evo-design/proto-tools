<a href="https://proto.evodesign.org/docs/tools/structure-prediction/opendde-v2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# OpenDDE-v2

![OpenDDE-v2](https://proto-bio.github.io/proto-assets/images/tool/opendde_v2/hero.png)

> [!NOTE]
> **License:** OpenDDE-v2 uses Apache-2.0 for code and Custom (OpenDDE-v2 Community License) for model weights and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE) and [model weights license](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md) for full terms.
>
> The `opendde_v2` weights are free for research, internal use, fine-tuning, and drug development by organizations of any size, and resulting drugs may be commercialized without a share of proceeds, subject to acknowledgment obligations once a molecule the model contributed to enters a pipeline, is transferred, or is sold (Sections 5 and 6). Running the model for anyone outside your organization, through an API, website, agent, workflow, or commissioned research and even when free, is an External Model Service that requires a prior signed written agreement with Aureka (Section 3). Redistribution must keep the copyright notice and include the license.

## Overview

OpenDDE-v2 is the 1B-parameter model in [Aureka AI Research](https://github.com/aurekaresearch)'s open, all-atom biomolecular co-folding engine [OpenDDE](https://github.com/aurekaresearch/OpenDDE), an AlphaFold3-family model that predicts the joint 3D structure of complexes mixing proteins, DNA, RNA, small-molecule ligands, and ions. This toolkit runs OpenDDE 2.0.0 with the `opendde_v2` checkpoints on a local GPU, with optional multiple-sequence alignments, and returns per-complex confidence metrics.

## Background

OpenDDE ([Aureka AI Research, 2026](https://arxiv.org/abs/2607.03787)) predicts the joint 3D structure of a biomolecular assembly from the sequences and chemical components it contains, folding complexes that mix proteins, DNA, RNA, and small-molecule ligands in one model. Each protein chain can be paired with a multiple-sequence alignment (MSA) of evolutionarily related sequences, whose covariation patterns supply the evolutionary signal the model uses to place residues. Architecturally it follows AlphaFold3: a single representation over input tokens and a pairwise representation over token pairs are refined by a Pairformer-style trunk, and a diffusion module denoises random coordinates into an all-atom structure. Several samples can be drawn per complex and ranked by confidence: per-residue predicted local distance difference test (pLDDT), global predicted distance error (gPDE), predicted template-modeling (pTM) and interface pTM (ipTM), combined into a ranking score.

OpenDDE 2.0.0 introduces the `opendde_v2` architecture, a wider 512-channel model (`c_s = c_z = 512`) with 1,021,060,914 parameters trained on structures up to a 2025-06-30 wwPDB data cutoff, against 656M parameters and a 2021-09-30 cutoff for `opendde_v1`. The v2 technical report describes a training update that folds in binding data from continuous evolution in yeast and high-throughput microdroplet screening. Two v2 checkpoints are released: `opendde_v2`, the general-purpose model, and `opendde_v2_co`, optimized for *de novo* binder and backbone design. Upstream, v2 also adds trunk-level distance-constraint conditioning and masked backbone design.

The reference implementation is open-sourced at [aurekaresearch/OpenDDE](https://github.com/aurekaresearch/OpenDDE) under Apache-2.0, while the v2 weights carry the separate OpenDDE-v2 Community License summarized above. It builds on ideas and components from [Protenix](https://github.com/bytedance/Protenix), [OpenFold](https://github.com/aqlaboratory/openfold), and [ColabFold](https://github.com/sokrypton/ColabFold).

### Learning Resources

- [OpenDDE-v2 Technical Report](https://github.com/aurekaresearch/OpenDDE/blob/main/assets/OpenDDE_v2.pdf) (Aureka AI Research) - the report introducing OpenDDE-v2, its closed-loop training data, and its structure prediction and binder design benchmarks.
- [OpenDDE Supported Models](https://github.com/aurekaresearch/OpenDDE/blob/main/docs/supported_models.md) (Aureka AI Research) - architecture sizes, data cutoffs, checkpoints, and SHA-256 digests for the v1 and v2 models.

## Tools

### OpenDDE-v2 Structure Prediction (`opendde-v2-prediction`)

Predicts the 3D structure of a biomolecular complex with the OpenDDE-v2 model. Each input complex can combine protein, DNA, RNA, and ligand chains; the assembly is returned as a predicted `Structure` per complex with confidence metrics: average pLDDT, pTM, interface pTM for multi-chain complexes, a global predicted distance error, and a ranking score.

#### Applications

This tool predicts the structure of multi-component assemblies such as protein-protein, protein-DNA, and protein-RNA complexes or protein-ligand binding poses with the larger, more recently trained v2 model. On multi-chain complexes, interface pTM and the global predicted distance error estimate how confidently the components are placed relative to each other, which helps rank predicted interfaces or refold designed binders before trusting them downstream.

#### Usage Tips

- **`model_checkpoint` selects the weights.** Pass a bundled model name, `opendde_v2` (default, general-purpose) or `opendde_v2_co` (design-optimized), both downloaded into `PROTO_MODEL_CACHE` when the environment is built and checked against upstream SHA-256 digests; or pass a path to a custom OpenDDE-v2 `.pt` checkpoint. A local path runs only on a local device.
- **`use_msa` defaults to `True`.** An MMseqs2 homology search generates an MSA for each protein chain; set it `False` to fold single-sequence, or attach precomputed MSAs to the input, which always take precedence. proto-tools gives every protein chain an MSA file (query-only when it has no hits), so OpenDDE does not query an MSA server. Keep MSAs on where possible: OpenDDE-v2's confidence drops more than v1's without them (human insulin folds at ipTM 0.80 with MSAs and 0.18 single-sequence).
- **`num_samples` draws independent diffusion samples.** OpenDDE draws `num_samples` (default `1`) structures per complex and keeps the best by ranking score, so raising it explores more candidate conformations at proportional cost. Predictions are stochastic; set `seed` for reproducibility, which runs OpenDDE with deterministic GPU algorithms.
- **`num_steps` and `num_cycles` trade accuracy for time.** `num_steps` (default `200`) sets the number of diffusion denoising steps and `num_cycles` (default `10`) sets the recycling iterations; upstream reports that 25 steps is usually sufficient for strong accuracy at much lower cost, while 200 is more stable on challenging targets.
- **Confidence is reported as pLDDT, pTM, ipTM, gPDE, and a ranking score.** `avg_plddt` (0 to 100) is the primary per-structure quality metric; `iptm` is 0.0 for single-chain inputs, and `gpde` is in angstroms. The structure's B-factors always carry per-atom pLDDT (0 to 100), so `Structure.per_residue_plddt` works like other predictors. Set `include_pae_matrix=True` to also attach the per-token PAE matrix (`pae`) and its mean (`avg_pae`), both in angstroms.
- **Constraint conditioning and design are not exposed.** The wrapper folds plain complexes: v2's native `distance_constraint` conditioning, masked backbone design with `X` positions, and Training-Free Guidance (TFG) constraints are not available through this tool, nor are OpenDDE's template and RNA MSA search pipelines (they need search databases and binaries setup does not install), so `opendde_v2_co` is used here for folding only.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every OpenDDE-v2 tool in this toolkit (`opendde-v2-prediction`).

- **Hosted serving needs an agreement with Aureka.** Local research, internal use, and drug development with the `opendde_v2` weights are free, but serving predictions to anyone outside your organization (an API, website, agent, workflow, or commissioned research, even free of charge) requires a prior signed written agreement with Aureka under Section 3 of the [OpenDDE-v2 Community License](https://github.com/aurekaresearch/OpenDDE/blob/main/LICENSE-OpenDDE-v2.md). For the Apache-2.0 v1 checkpoints, use the `opendde` toolkit (`opendde-prediction`).
- **Requires a GPU.** OpenDDE runs through a PyTorch backend and needs an NVIDIA GPU; CPU execution is not practical for a 1B-parameter model.
- **The model stays loaded between predictions.** The worker builds OpenDDE's inference runner once and reuses it for every complex and call; it reloads only when the checkpoint, a sampling setting (`num_samples`, `num_steps`, `num_cycles`) or the device changes.
- **Triangle kernels use cuEquivariance; OpenDDE-Kernel is not installed.** On Linux x86_64 the environment installs cuEquivariance 0.13 CUDA 12 builds, which OpenDDE's triangle attention and multiplication pick up automatically. The optional [OpenDDE-Kernel](https://github.com/aurekaresearch/OpenDDE-Kernel) acceleration targets CUDA 13 and is not included, so inference runs the standard OpenDDE path.
- **Predictions are stochastic.** Structures come from a diffusion process, so repeated runs vary unless sampling is seeded.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
