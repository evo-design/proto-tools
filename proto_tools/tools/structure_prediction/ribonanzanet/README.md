<a href="https://bio-pro.mintlify.app/tools/structure-prediction/ribonanzanet"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# RibonanzaNet

> [!NOTE]
> **License:** RibonanzaNet is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/Shujun-He/RibonanzaNet/blob/main/LICENSE) for full terms.

## Overview

[RibonanzaNet](https://github.com/Shujun-He/RibonanzaNet) is a transformer, built by Shujun He with the Das Lab at Stanford, that predicts the chemical reactivity of every nucleotide in an RNA from its sequence. It returns two profiles per RNA: 2A3, a SHAPE reagent that acylates flexible ribose 2'-hydroxyls, and DMS, which methylates unpaired A and C bases. These profiles are a measurable, structure-dependent readout that does not rely on a thermodynamic energy model.

## Background

Chemical mapping probes RNA structure in solution: nucleotides that are unpaired or flexible react with the probe, and paired or protected ones do not. Ribonanza ([He et al., 2024](https://doi.org/10.1101/2024.02.24.581671)) measured 2A3 and DMS profiles for about two million diverse sequences, many designed by Eterna players, and ran a Kaggle competition on predicting them. RibonanzaNet distills the top competition models into one network that combines sequence attention with a pairwise representation, so long-range base pairing can inform each nucleotide's prediction.

The bundled checkpoint is the base 2A3/DMS model published in the Das Lab's [rnet-inference](https://github.com/DasLab/rnet-inference) repository. Predictions are on the scale of the Ribonanza training targets: roughly 0 for protected nucleotides and around 1 for fully reactive ones, with no clipping applied.

## Tools

### RibonanzaNet Chemical Reactivity (`ribonanzanet-reactivity`)

Predicts a 2A3 and a DMS reactivity value for every nucleotide of each input RNA, returned 5' to 3' in input order.

#### Applications

Use this to check whether a designed RNA's predicted solution behavior matches a target pattern (reactive loops, protected stems), to compare candidate designs against a measured chemical-mapping profile, or as a learned structure check independent of minimum-free-energy folding.

#### Usage Tips

- **Read DMS mainly at A and C.** DMS methylates unpaired A and C; predicted DMS values at G and U carry little structural information.
- **Inputs are RNA over A/C/G/U.** Sequences are uppercased and T is read as U; other characters, including N, are rejected because the model was trained without them.
- **Long sequences cost quadratic memory.** The pairwise representation grows with the square of the length; the training data were mostly 100 to 200 nt, so predictions on much longer RNAs are extrapolations.
- **`model_checkpoint` (default `ribonanzanet`) also accepts a path** to a state dict with the published architecture, for example a fine-tuned copy.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every RibonanzaNet tool in this toolkit (`ribonanzanet-reactivity`).

- **Runs on GPU by default and also on CPU.** The model has about 11 M parameters; set `device="cpu"` for small batches without a GPU.
- **Deterministic.** Each sequence gets one forward pass with no sampling, so repeated calls return the same profile.
- **No Kaggle login needed.** The model code and checkpoint are downloaded from public GitHub repositories pinned to a commit and a SHA-256. The Deg and Drop fine-tuned variants are distributed through Kaggle and are not bundled.
