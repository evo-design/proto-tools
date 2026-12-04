<a href="https://bio-pro.mintlify.app/tools/structure-prediction/immunebuilder"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ImmuneBuilder

> [!NOTE]
> **License:** ImmuneBuilder uses BSD-3-Clause for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/oxpig/ImmuneBuilder/blob/main/LICENSE) and [model weights license](https://doi.org/10.5281/zenodo.7258553) for full terms.

## Overview

ImmuneBuilder, from the Oxford Protein Informatics Group, is a set of deep-learning models that predict the structures of immune proteins from sequence in seconds. This toolkit wraps ABodyBuilder2, for paired antibody Fvs, and NanoBodyBuilder2, for single-domain antibodies (VHHs). Each returns a refined model with a per-residue error estimate.

## Background

General protein structure predictors spend most of their cost on MSAs and still struggle with the hypervariable CDR loops that matter most for antibodies. ImmuneBuilder ([Abanades et al., 2023](https://doi.org/10.1038/s42003-023-04927-7)) trains AlphaFold2-style structure modules directly on antibody, nanobody and T-cell receptor structures from SAbDab, without MSAs. Each model is an ensemble of four networks; the prediction closest to their consensus is kept and refined with OpenMM, and the spread of the four predictions at each residue serves as its error estimate. ABodyBuilder2 predicted CDR-H3 loops about as accurately as AlphaFold-Multimer at a small fraction of the cost.

## Tools

### ABodyBuilder2 Prediction (`abodybuilder2-prediction`)

Predicts the Fv structure of paired VH/VL antibodies (chains `H` and `L`).

#### Applications

Model designed or repertoire antibodies for structure-based scoring, epitope analysis or developability checks.

#### Usage Tips

- **Give paired variable regions.** Both chains are numbered with ANARCI; residues outside the variable domains are dropped from the model.
- **`residue_errors` follow the model's residues.** They are also written as B-factors; CDR-H3 usually has the largest error.

### NanoBodyBuilder2 Prediction (`nanobodybuilder2-prediction`)

Predicts the structure of single-domain antibodies (chain `H`).

#### Applications

Model nanobody designs or libraries, which ABodyBuilder2 cannot model without a light chain.

#### Usage Tips

- **Give the VHH as `heavy_chain` with no light chain.**
- **Error estimates are larger than for paired Fvs,** mostly because nanobody CDR3s are long and varied.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to both tools in this toolkit (`abodybuilder2-prediction`, `nanobodybuilder2-prediction`).

- **CPU only.** The networks are small, so prediction runs on CPU in seconds; OpenMM refinement uses the worker's allocated CPUs. Set `refine=False` to return the raw network output.
- **Weights.** The environment setup downloads the four antibody and four nanobody networks (1.4 GB, Zenodo 7258553) once into the weights cache and verifies their checksums.
- **Numbering.** Models are numbered in IMGT by default; set `numbering_scheme` to write another scheme.
