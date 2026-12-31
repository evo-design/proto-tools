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

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### OpenDDE-v2 Structure Prediction (`opendde-v2-prediction`)

Predicts the 3D structure of a biomolecular complex with the OpenDDE-v2 model. Each input complex can combine protein, DNA, RNA, and ligand chains; the assembly is returned as a predicted `Structure` per complex with confidence metrics: average pLDDT, pTM, interface pTM for multi-chain complexes, a global predicted distance error, and a ranking score.

#### Applications

This tool predicts the structure of multi-component assemblies such as protein-protein, protein-DNA, and protein-RNA complexes or protein-ligand binding poses with the larger, more recently trained v2 model. On multi-chain complexes, interface pTM and the global predicted distance error estimate how confidently the components are placed relative to each other, which helps rank predicted interfaces or refold designed binders before trusting them downstream.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th><code>opendde-v2-prediction</code></th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center" nowrap>✓ reference, colabfold</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center" nowrap>✓ reference, colabfold</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center" nowrap>✓ colabfold</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
