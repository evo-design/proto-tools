<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/crispron"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# CRISPRon

> [!NOTE]
> **License:** CRISPRon has an AGPL-3.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/RTH-tools/crispron/blob/main/LICENSE) for full terms.

## Overview

[CRISPRon](https://github.com/RTH-tools/crispron) is a deep-learning model from the Gorodkin and Luo groups that predicts SpCas9 gRNA on-target efficiency, as indel frequency, from a 30-nt target context and the gRNA-target binding energy. This toolkit runs the published six-model ensemble.

## Background

CRISPRon was trained on indel frequencies for 23,902 gRNAs: 10,592 newly measured with a surrogate target library in human cells, plus published data including the Kim et al. 2019 DeepSpCas9 set ([Xiang et al. 2021](https://doi.org/10.1038/s41467-021-23576-0)). Besides the one-hot sequence, the network takes the gRNA-target binding energy delta G_B from the CRISPRoff energy model ([Alkan et al. 2018](https://doi.org/10.1186/s13059-018-1534-x)). That energy combines the RNA-DNA hybrid energy, the DNA duplex opening energy and the spacer's RNA self-folding energy, and the paper identifies it as a major contributor to predicted Cas9 activity.

## Tools

### CRISPRon On-Target Score (`crispron-score`)

Scores contexts arranged as four upstream bases, the 20-base protospacer, a three-base NGG PAM, and three downstream bases, the layout CRISPRon's `get_30mers_from_fa.py` extracts. Each result carries the ensemble-mean predicted indel frequency (`metrics.score`) and the delta G_B fed to the model (`binding_energy`, kcal/mol).

#### Applications

- Rank PAM-compatible SpCas9 guide candidates for a knockout, alongside Rule Set 3 or DeepSpCas9 as an independent second score.
- Compare `binding_energy` across candidates, since delta G_B is the model's main non-sequence input.

#### Usage Tips

- **Supply the full 30-nt context** in the target-strand orientation; an isolated 20-mer is rejected.
- **Scores are indel frequencies (%),** comparable within CRISPRon but not calibrated against other models' scales.
- Off-target specificity is not assessed; pair this with an off-target search such as Cas-OFFinder.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Runs on CPU** in an isolated Python 3.11 environment with TensorFlow 2.15, which loads the published Keras SavedModels.
- **Weights.** `setup.sh` checks out the models from the authors' repository at a pinned commit and downloads the CRISPRoff 1.1.2 energy model from rth.dk, checked against its SHA-256.
- **ViennaRNA.** The spacer self-folding energy uses the ViennaRNA 2.7.2 Python bindings, rounded to the two decimals RNAfold prints, in place of CRISPRoff's RNAfold subprocess. Upstream notes that ViennaRNA versions other than 2.2.5 can shift this energy slightly.
- **Batched.** One call scores many contexts; results preserve input order.
