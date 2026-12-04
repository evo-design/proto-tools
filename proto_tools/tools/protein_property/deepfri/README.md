<a href="https://bio-pro.mintlify.app/tools/protein-property/deepfri"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepFRI

> [!NOTE]
> **License:** DeepFRI is open source and free for academic and commercial use under a BSD-3-Clause license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/flatironinstitute/DeepFRI/blob/master/LICENSE) for full terms.

## Overview

[DeepFRI](https://github.com/flatironinstitute/DeepFRI), developed at the Flatiron Institute, predicts protein function as [Gene Ontology](https://geneontology.org/) (GO) terms and [Enzyme Commission](https://en.wikipedia.org/wiki/Enzyme_Commission_number) (EC) numbers. This toolkit wraps DeepFRI's sequence-only DeepCNN models, which score a protein from its amino-acid sequence alone and return a probability for every term in each head's vocabulary.

## Background

DeepFRI was introduced as a graph convolutional network that combines a protein language model's residue features with a contact map from an experimental or predicted structure, trained on PDB and SWISS-MODEL chains annotated with GO terms and EC numbers ([Gligorijević et al., 2021](https://doi.org/10.1038/s41467-021-23303-9)). The same release ships DeepCNN models that apply a bank of 1D convolutions of different widths to a one-hot encoded sequence. The paper uses DeepCNN as the sequence-only baseline, and the structure-based model outperforms it.

Each ontology is a separate multi-label head: molecular function (`mf`, 942 terms), biological process (`bp`, 3,442 terms), cellular component (`cc`, 555 terms) and EC numbers (`ec`, 1,376 four-level numbers). Every term gets an independent probability, and upstream reports the terms scoring at least 0.1. Because GO is hierarchical, a confident specific term usually comes with its ancestors.

## Tools

### DeepFRI Sequence Function Prediction (`deepfri-sequence`)

Predicts GO terms and EC numbers for protein sequences with the DeepCNN heads, returning the reported terms sorted by score and optionally every term's score.

#### Applications

Use it as a quick, structure-free functional annotation of designed or uncharacterized proteins, or as a secondary check on a function claim made by a stronger method such as homology search against curated databases.

#### Usage Tips

- **DeepFRI is a weak oracle; treat it as a secondary check.** Its precision is low for specific, rarely annotated GO terms and for fourth-level EC numbers. Broad terms (for example "ATP binding", "DNA binding") are more reliable. A missing term is weak evidence of absence. Do not use a DeepFRI score as the only reward or filter for a function; pair it with homology or domain evidence.
- **Scores are not calibrated across terms.** A score of 0.1 is only upstream's reporting cutoff, not a significance threshold. Compare a term's score across sequences, not across terms. Set `include_all_scores=True` to read a term that fell below the cutoff.
- **`ontologies` selects the heads.** Each head loads a separate model on first use, so request only the heads you need. The default is `["mf"]`, as upstream.
- **The vocabulary is fixed at training time (2019-2020 annotations).** A term outside a head's vocabulary can never be predicted.
- **Scores depend on the model release.** This toolkit runs the "newest" (CPU) release. For upstream's README example, parvalbumin (PDB 1S3P), its top molecular-function term is still calcium ion binding (GO:0005509), but at 0.137 rather than the 0.998 the README reports with the GPU release. Use relative scores, not fixed cutoffs, when comparing sequences.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every DeepFRI tool in this toolkit (`deepfri-sequence`).

- **CPU only and deterministic.** The DeepCNN heads run on CPU TensorFlow 2.11 and return the same scores for identical inputs. The "newest" model release, which upstream recommends for CPU, is downloaded on first setup (about 870 MB, of which only the DeepCNN files are kept).
- **Structure-based prediction is not wrapped yet.** DeepFRI's stronger graph convolutional models, which need a structure or contact map, are not part of this toolkit.
- **Results are index-aligned with the input.** Each prediction corresponds to the input sequence at the same position.
