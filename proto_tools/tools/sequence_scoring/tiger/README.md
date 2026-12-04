<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/tiger"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# TIGER

> [!NOTE]
> **License:** TIGER is licensed under Custom (NYGC Software License Agreement, Single User, Academic and Non-Commercial Research) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/daklab/tiger/blob/main/LICENSE) for full terms.

> TIGER is not downloaded by proto-tools. Its license is accepted by downloading it, so you stage it yourself once; see [SETUP.md](SETUP.md). Please cite Wessels et al. (2024) and, as the license requires, "Andrew Stirn, tiger. New York Genome Center".

## Overview

TIGER (Targeted Inhibition of Gene Expression via guide RNA design) is a deep learning model from the Sanjana and Knowles labs at the New York Genome Center ([daklab/tiger](https://github.com/daklab/tiger)) that predicts how strongly an RfxCas13d (CasRx) guide RNA knocks down its target RNA. Given a transcript, it scores every 23-nt guide that tiles it.

## Background

Cas13d is an RNA-targeting CRISPR nuclease: a 23-nt spacer base-pairs with a complementary site on the target RNA and the enzyme cleaves it. Guide efficacy varies widely along a transcript. [Wessels et al. (2024)](https://doi.org/10.1038/s41587-023-01830-8) measured knockdown for hundreds of thousands of perfect-match and mismatched guides in pooled screens and trained TIGER to predict the target's log fold change from the target site, 3 nt of 5' flanking context and the guide. A calibrated prediction is then mapped to a guide score in [0, 1].

## Tools

### TIGER Cas13d Guide Activity (`tiger-on-target`)

Tiles each transcript with every 23-nt guide that has 3 nt of upstream context and returns each guide's calibrated LFC estimate and guide score, as upstream's `all` on-target mode does.

#### Applications

Use this to pick the most active Cas13d guides against a transcript, to compare candidate target regions, or as a learned activity oracle when designing guides.

#### Usage Tips

- **Give the sense strand of the target.** Write the transcript 5' to 3' as it appears in the RNA (A/C/G/T; U is read as T). The tool returns the spacer, which is the reverse complement of each target site.
- **Positions are 1-indexed target-site starts.** The first 3 nt are context only, so a transcript of length L yields L - 25 guides, the first starting at position 4.
- **Rank by `guide_score`.** Higher scores predict stronger knockdown; `lfc_estimate` is the calibrated predicted log fold change (more negative is stronger).
- **No off-target or titration search.** Upstream's off-target scan against GENCODE and its titration mode are not wrapped.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every TIGER tool in this toolkit (`tiger-on-target`).

- **Gated, user-staged, and local-only by license.** The NYGC single-user license treats downloading TIGER as accepting it and forbids redistributing it or serving it to anyone else, so proto-tools never downloads or bundles it. Stage upstream `tiger.py`, `model/` and the two parameter pickles in the managed cache or point `PROTO_TIGER_WEIGHTS_DIR` at them ([SETUP.md](SETUP.md)). The tool is registered `local_only` and never runs on a remote worker. An unstaged host skips cleanly; a staged copy that differs from the pinned version fails fast.
- **Runs upstream's own code.** The worker imports the staged `tiger.py` and calls its `process_data`, `calibrate_predictions` and `score_predictions`, so predictions are upstream's. It runs on CPU with TensorFlow 2.11 in a Python 3.10 environment, the versions upstream pins.
