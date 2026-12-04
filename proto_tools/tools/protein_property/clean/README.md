<a href="https://bio-pro.mintlify.app/tools/protein-property/clean"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# CLEAN

> [!NOTE]
> **License:** CLEAN is licensed under Custom (UIUC Non-Exclusive Research Use License) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/tttianhao/CLEAN/blob/main/NON-EXCLUSIVE%20RESEARCH%20USE%20LICENSE%20FOR%20CLEAN%20SOFTWARE.pdf) for full terms.

## Overview

[CLEAN](https://github.com/tttianhao/CLEAN) (Contrastive Learning-enabled Enzyme ANnotation), from Huimin Zhao's group at the University of Illinois Urbana-Champaign, assigns [Enzyme Commission (EC) numbers](https://en.wikipedia.org/wiki/Enzyme_Commission_number) to protein sequences. It embeds a sequence with ESM-1b, projects it into a space trained so that enzymes with the same EC number cluster together, and calls the EC numbers whose cluster centers sit closest.

## Background

EC numbers classify enzymes by the reaction they catalyze in four levels (class, subclass, sub-subclass, serial number). Sequence-similarity transfer (BLASTp against annotated enzymes) is the classic way to annotate a new enzyme, but it fails for remote homologs and for EC numbers with few characterized members. CLEAN ([Yu et al., 2023](https://doi.org/10.1126/science.adf2465)) instead trains a small feed-forward network on top of frozen [ESM-1b](https://doi.org/10.1073/pnas.2016239118) mean embeddings with a contrastive (triplet) loss over Swiss-Prot enzymes, so that proteins sharing an EC number are pulled together and others pushed apart. Each EC number is represented by the mean embedding (cluster center) of its training proteins, and a query is scored by its Euclidean distance to every center.

The distances are turned into calls in one of two ways. *Maximum separation* looks at the 10 nearest centers and keeps those before the largest jump in distance, with no parameter to tune; the paper reports it as the more accurate of the two. *P-value* calling ranks each candidate distance against distances from a random background of training proteins and keeps the candidates below a chosen rank threshold. A Gaussian-mixture ensemble fitted by the authors turns each distance into a confidence that it reflects a true annotation. The pretrained models cover the 5,242 EC numbers in Swiss-Prot (2022) (`split100`) or a 70%-identity clustering of it (`split70`); an EC number absent from training can never be predicted.

## Tools

### CLEAN EC Prediction (`clean-predict`)

Predicts EC numbers for protein sequences, returning the called EC numbers with their distances and GMM confidences plus the 10 nearest EC cluster centers.

#### Applications

Annotating enzymes of unknown function, checking whether a designed or mutated enzyme still looks like its intended EC class, and scoring generated sequences against a target EC number by their distance to its cluster center.

#### Usage Tips

- **`model_checkpoint` picks the training set.** `split100` (the default, and what upstream's FASTA inference script uses) was trained on all Swiss-Prot enzymes; `split70` on a 70%-identity clustering. Both share upstream's GMM confidence ensemble.
- **`ec_calling` decides how many EC numbers are called.** `max_separation` (default) needs no threshold. `p_value` calls every nearest candidate whose distance ranks at or below `p_value` x background size among `nk_random` thousand random training proteins, which lets you trade precision for recall. The nearest EC is always called.
- **Rank against a target EC with `nearest_ecs`.** It always holds the 10 nearest cluster centers, whether called or not, so a lower distance to a specific EC can be read off even when it is not the top call.
- **Long sequences are truncated.** ESM-1b sees only the first 1,022 residues, as in upstream's embedding step; the tool logs a warning when this happens.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every CLEAN tool in this toolkit (`clean-predict`).

- **GPU by default, CPU works.** ESM-1b (650M parameters, about 2.6 GB in float32) dominates runtime and memory; the CLEAN projection and distance search are cheap.
- **Large first-time download.** Setup fetches the pinned upstream repository (about 100 MB, including the training labels), the CLEAN pretrained archive from Google Drive (148 MB) and the ESM-1b checkpoint (7.8 GB) into the weights cache.
- **Deterministic.** The p-value background is drawn with upstream's fixed seed (1234), so results do not vary between runs or with batch composition.
- **Research use only.** CLEAN's code and pretrained weights are for non-profit research, academic and personal use; commercial use needs a license from the University of Illinois (<otm@illinois.edu>), and reports using it must acknowledge and cite it, per the license. The ESM-1b encoder it embeds sequences with is [MIT](https://github.com/facebookresearch/esm/blob/main/LICENSE).
