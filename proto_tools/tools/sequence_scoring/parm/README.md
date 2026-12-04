<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/parm"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# PARM

> [!NOTE]
> **License:** PARM is licensed under Custom (Oncode Evaluation Software License Agreement) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/vansteensellab/PARM/blob/main/LICENSE) for full terms.
>
> PARM is licensed only to users who agree to the Oncode Evaluation Software License Agreement, which allows evaluation and academic research use and forbids distributing the software or creating derivative works. proto-tools therefore never downloads PARM: read the license, stage the upstream repository (its `PARM/` package and `pre_trained_models/`) yourself, and point the tool at it. See [SETUP.md](SETUP.md) for setup steps. Commercial use requires contacting Oncode (<valorization@oncode.nl>). Please cite Barbadilla-Martínez et al. (2026).

## Overview

[PARM](https://github.com/vansteensellab/PARM) (Promoter Activity Regulatory Model), from the van Steensel and de Ridder labs, is a lightweight convolutional network trained on massively parallel reporter assays (MPRAs) of human promoters. One model per cell line predicts the autonomous activity of a DNA sequence of up to 600 bp in nine human cell lines. This toolkit runs the staged upstream models and returns one fold-averaged prediction per sequence and cell line.

## Background

A [promoter](https://en.wikipedia.org/wiki/Promoter_(genetics)) is the DNA around a gene's transcription start site where RNA polymerase II and the general transcription machinery assemble. How often transcription starts there is set largely by the transcription factor (TF) binding sites the promoter carries. Most human promoters are broadly active, but a minority depend on cell-type-specific TFs. A [massively parallel reporter assay](https://en.wikipedia.org/wiki/Massively_parallel_reporter_assay) measures that autonomous activity directly: each fragment drives a barcoded reporter, and the barcode counts in RNA versus DNA give its activity without the influence of distal enhancers or chromatin context.

PARM was trained on promoter MPRA measurements in AGS, HAP1, HCT116, HEK293, HepG2, K562, LNCaP, MCF7 and U2OS cells, using promoter fragments of up to 600 bp ([Barbadilla-Martínez et al., 2026](https://doi.org/10.1038/s41586-025-10093-z)). Each cell line has its own ResNet-style network with attention pooling, trained five times on different validation folds, and the prediction is the average of the five fold models in log2 reads per million (log2 RPM). Because the networks are small, they score many sequences quickly and support in silico mutagenesis, which upstream uses to point to the TFs that activate or repress a promoter.

## Tools

### PARM Promoter Activity (`parm-score`)

Scores DNA sequences of up to 600 bp with the PARM model of each requested cell line, returning one fold-averaged predicted activity (log2 RPM) per sequence and cell line.

#### Applications

Use it to rank candidate or designed promoters by predicted strength, or to compare a sequence's predicted activity across cell lines when designing a promoter for a cell-type-specific activity pattern. It is also a fast reward or filter for generative promoter design, since a 230 bp core scores in milliseconds per cell line.

#### Usage Tips

- **Predictions are log2 RPM and never negative.** The pre-trained models use a Poisson loss, so the output passes through a ReLU. Most random or inactive sequences score near 0. In the AGS held-out test split, measured activity has a median of 0 and only about 1% of fragments reach 4 log2 RPM.
- **Short sequences are centered and zero-padded on both flanks to 600 bp.** This is what upstream `parm predict` does, and it matches how the models were trained. Sequences longer than 600 bp are rejected rather than truncated. `N` is accepted and encoded as an all-zero position. Any other character is an error.
- **`cell_types` picks the models to run.** Each cell line adds five fold models per batch, so request only the lines you need when throughput matters. Results are keyed by cell line in `scores`.
- **`model_checkpoint` is `"parm"` or a directory you trained.** `"parm"` uses the staged upstream `pre_trained_models/`. Anything else is read as a directory with the same layout: one `<cell>/` folder of `*.parm` fold files per requested cell line, trained with upstream defaults (L_max 600, filter size 125, Poisson loss).
- **`batch_size` only changes throughput.** Every sequence is padded to the same 600 bp, so the batch size does not change the predictions. Upstream's CLI default is 1. The default here is 64.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every PARM tool in this toolkit (`parm-score`).

- **Gated software, and local-only by license.** PARM's code and pre-trained models are licensed only to users who accept the Oncode evaluation license, which forbids distributing them, so the upstream repository is staged by hand once and never downloaded by proto-tools. The tool is registered `local_only` and never runs on a remote or hosted worker. Stage the repository in the managed cache so it is found with no environment variable, or set `PROTO_PARM_WEIGHTS_DIR` to its root. See [SETUP.md](SETUP.md). A host with nothing staged skips cleanly, and a staging that is set but incomplete fails fast with an actionable message.
- **Upstream code runs unmodified.** The worker imports the staged package's own model loader (`load_PARM`) and one-hot encoder (`sequence_to_onehot`) and averages the fold outputs as `parm predict` does. Nothing from PARM is copied into proto-tools. The wrapper was checked against upstream commit 260a2708 (PARM 0.2.6), and the staged version is returned as `parm_version` in the output metadata. Earlier releases (0.1.x) padded only to the batch's own length, so their CLI gives different numbers for sequences shorter than 600 bp.
- **CPU by default.** The models are small, so CPU is enough for most workloads. Set `device='cuda'` to run on a GPU when one is available.
- **Deterministic and cacheable.** The models are fixed and no sampling is involved, so the tool declares no seed and caches results.
