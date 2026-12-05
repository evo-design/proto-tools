<a href="https://bio-pro.mintlify.app/tools/protein-property/thermompnn"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ThermoMPNN

> [!NOTE]
> **License:** ThermoMPNN is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/Kuhlman-Lab/ThermoMPNN/blob/main/LICENSE) for full terms.
>
> - The trained checkpoint and the ProteinMPNN encoder weights it builds on ship in the same repository under the same MIT license.

## Overview

ThermoMPNN, from the Kuhlman Lab at UNC Chapel Hill ([Kuhlman-Lab/ThermoMPNN](https://github.com/Kuhlman-Lab/ThermoMPNN)), predicts how much a single amino acid substitution changes a protein's folding stability (ΔΔG) from its 3D structure. One forward pass scores all 19 substitutions at every position, so a whole site-saturation scan of a domain takes about a second on a GPU.

## Background

Protein stability is the free energy gap between the folded and unfolded states, and most point mutations reduce it. ThermoMPNN ([Dieckhaus et al., 2024](https://doi.org/10.1073/pnas.2314853121)) reuses the structure encoder of the inverse-folding model ProteinMPNN ([Dauparas et al., 2022](https://doi.org/10.1126/science.add2187)): per-residue embeddings from the frozen encoder pass through a light-attention block and a small MLP that outputs a score for each amino acid, and the ΔΔG of a substitution is the mutant's score minus the wild type's. It was trained on the mega-scale cDNA display proteolysis dataset ([Tsuboyama et al., 2023](https://doi.org/10.1038/s41586-023-06328-6)), hundreds of thousands of measured single mutants across a few hundred small domains, with training, validation and test proteins split by sequence similarity.

The model scores one chain at a time and reads only backbone atoms, so it needs a structure but not side chains. A predicted structure works; the training structures were themselves AlphaFold models.

## Tools

### ThermoMPNN ΔΔG (`thermompnn-ddg`)

Predicts ΔΔG in kcal/mol for every single-residue substitution of one chain of each input structure.

#### Applications

Find stabilizing point mutations for a protein of interest, rank designed variants by predicted stability, flag destabilizing mutations before expression, or score the mutations a design method proposes against a structure of the parent protein.

#### Usage Tips

- **Negative ΔΔG is stabilizing.** Values are ΔG(mutant) − ΔG(wild type) of folding, in kcal/mol, the convention ThermoMPNN was trained with. Sort ascending to find the most stabilizing substitutions.
- **Any structure source works.** Pass PDB or mmCIF text, a file path, or a `Structure` object. Without an experimental structure, predict one with `esmfold-prediction` and pass its output structure directly.
- **`chain_id` picks the chain.** The default is the structure's first protein chain. Only that chain is read, so partner chains in a complex do not affect the prediction.
- **Residue labels follow the structure's numbering.** `mutation` and `residue_number` use the author residue numbers, so `S96A` refers to residue 96 of the input file; `sequence_index` is the 1-indexed position in the returned `sequence`. Missing and non-standard residues are skipped, as upstream does.
- **Single mutants only.** ΔΔGs of separate substitutions are not additive in general; the model was trained and evaluated on single mutants.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every ThermoMPNN tool in this toolkit (`thermompnn-ddg`).

- **Small and fast.** The checkpoint is 39 MB and the ProteinMPNN encoder 7 MB, both downloaded when the environment is built. A GPU is the default (`device="cuda"`); `device="cpu"` also works for single domains.
- **Predictions are deterministic.** There is no sampling, so identical inputs return identical values.
- **Training data overlap.** The default checkpoint was trained on the mega-scale dataset's training proteins. Evaluating it on those proteins, or close homologs, overstates its accuracy; the upstream repository lists the splits.
