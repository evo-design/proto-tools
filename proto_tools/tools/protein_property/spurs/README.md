<a href="https://bio-pro.mintlify.app/tools/protein-property/spurs"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# SPURS

> [!NOTE]
> **License:** SPURS is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/luo-group/SPURS/blob/main/LICENSE) for full terms.
>
> - The published checkpoints on [Hugging Face](https://huggingface.co/cyclization9/SPURS) are MIT-tagged and ungated; the ESM2-650M backbone is MIT ([fair-esm](https://github.com/facebookresearch/esm/blob/main/LICENSE)).

## Overview

SPURS, from Yunan Luo's group at Georgia Tech ([luo-group/SPURS](https://github.com/luo-group/SPURS)), predicts how much a single amino acid substitution changes a protein's folding stability (ΔΔG) from its sequence and 3D structure. One forward pass returns the ΔΔG of all 19 substitutions at every position, so a whole site-saturation scan of a domain takes about a second on a GPU.

## Background

Protein stability is the free energy gap between the folded and unfolded states, and most point mutations reduce it. SPURS ([Li and Luo, 2025](https://doi.org/10.1038/s41467-025-67609-4)) "rewires" two generative models: a ProteinMPNN encoder turns the backbone into per-residue structure features, and an adapter injects them into the ESM2-650M protein language model ([Lin et al., 2023](https://doi.org/10.1126/science.ade2574)); a small head on the combined representation outputs a ΔΔG for each amino acid at each position. It was trained on the mega-scale cDNA display proteolysis dataset ([Tsuboyama et al., 2023](https://doi.org/10.1038/s41586-023-06328-6)) with the training, validation and test protein splits of ThermoMPNN. On the 28 held-out Megascale test proteins the authors report a median per-protein Spearman correlation of 0.83, against 0.77 for ThermoMPNN.

The model scores one chain at a time. A predicted structure works; the training structures were themselves AlphaFold models.

## Tools

### SPURS ΔΔG (`spurs-ddg`)

Predicts ΔΔG in kcal/mol for every single-residue substitution of one chain of each input structure.

#### Applications

Find stabilizing point mutations for a protein of interest, rank designed variants by predicted stability, flag destabilizing mutations before expression, or score the mutations a design method proposes against a structure of the parent protein.

#### Usage Tips

- **Negative ΔΔG is stabilizing.** Values are ΔG(mutant) − ΔG(wild type) of folding, in kcal/mol, the convention SPURS was trained with; the authors call ΔΔG < −0.5 stabilizing. Sort ascending to find the most stabilizing substitutions.
- **Any structure source works.** Pass PDB or mmCIF text, a file path, or a `Structure` object. Without an experimental structure, predict one with `esmfold-prediction` and pass its output structure directly.
- **The chain must be complete.** SPURS embeds the chain's sequence with ESM2, so a chain with missing residues (a numbering gap) or non-standard residues is rejected; model the missing residues, or use a predicted structure.
- **`chain_id` picks the chain.** The default is the structure's first protein chain. Only that chain is read, so partner chains in a complex do not affect the prediction.
- **Residue labels follow the structure's numbering.** `mutation` and `residue_number` use the author residue numbers, so `S96A` refers to residue 96 of the input file; `sequence_index` is the 1-indexed position in the returned `sequence`.
- **Single mutants only.** The published `spurs` checkpoint scores single substitutions; upstream's separate multi-mutant model is not wrapped here.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every SPURS tool in this toolkit (`spurs-ddg`).

- **GPU recommended.** The environment build downloads the 2.7 GB SPURS checkpoint, and the first call fetches ESM2-650M (2.5 GB) into the toolkit's torch cache. The default is `device="cuda"`; `device="cpu"` also works, more slowly.
- **Predictions are deterministic.** There is no sampling, so identical inputs return identical values.
- **Training data overlap.** The checkpoint was trained on the mega-scale dataset's training proteins. Evaluating it on those proteins, or close homologs, overstates its accuracy; the ThermoMPNN repository lists the splits.
