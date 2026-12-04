<a href="https://bio-pro.mintlify.app/tools/protein-property/temstapro"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# TemStaPro

> [!NOTE]
> **License:** TemStaPro is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/ievapudz/TemStaPro/blob/main/LICENCE.md) for full terms.

## Overview

[TemStaPro](https://github.com/ievapudz/TemStaPro), developed at Vilnius University with CasZyme, predicts protein thermostability from sequence alone. For each protein it reports the probability that the protein comes from an organism whose growth temperature is at or above each of several thresholds between 40 and 65 °C (optionally up to 80 °C), together with the temperature range those predictions place it in. This makes it a fast, alignment-free way to screen designed or natural sequences for thermostability.

## Background

The thermostability of a protein is tied to the temperature its source organism grows at: proteins from [thermophiles](https://en.wikipedia.org/wiki/Thermophile) and hyperthermophiles stay folded and active at temperatures that denature most mesophilic proteins. Growth temperatures are known for far more organisms than melting temperatures are measured for proteins, so they give a large, if indirect, source of labels for learning which sequence features go with heat tolerance.

TemStaPro ([Pudžiuvelytė et al., 2024](https://doi.org/10.1093/bioinformatics/btae157)) embeds each sequence with the ProtT5-XL [protein language model](https://en.wikipedia.org/wiki/Large_language_model) ([Elnaggar et al., 2022](https://doi.org/10.1109/TPAMI.2021.3095381)) and averages the per-residue embeddings into one 1024-dimensional vector. A small multilayer perceptron per temperature threshold, trained on about a million proteins labelled by their organism's growth temperature, then classifies that vector. Five classifiers trained with different seeds are averaged at each threshold. Reading the thresholded predictions from the lowest threshold upward (left-hand label) and from the highest downward (right-hand label) assigns a temperature range. When the two scans disagree, the predictions are not monotonic and TemStaPro reports a clash.

### Learning Resources

- [TemStaPro datasets (Zenodo)](https://zenodo.org/records/7743638) (Pudžiuvelytė et al.) - the training, validation and test sets behind the classifiers.

## Tools

### TemStaPro Thermostability (`temstapro-predict`)

Embeds each protein with ProtT5-XL and returns, per protein, the ensemble-mean probability of thermostability at every threshold, the left-hand and right-hand temperature-range labels, a clash flag and, with `more_thresholds`, a thermophilicity class.

#### Applications

- Screening designed or mutated sequences for predicted thermostability before expression.
- Ranking homologs or variants by the probability of coming from a thermophilic organism.
- Providing a sequence-only thermostability signal alongside melting-temperature regressors such as DeepSTABp.

#### Usage Tips

- **Probabilities are about growth temperature, not melting temperature.** `prob_t65` near 1 means the protein resembles proteins of organisms that grow at 65 °C or above. It is not a predicted melting temperature.
- **`more_thresholds` extends the range to 80 °C.** It adds the 70, 75 and 80 °C classifiers and a `thermophilicity` label (`mesophilic`, `thermophilic`, `hyperthermophilic`, or `undetermined` when the two labels disagree).
- **Check `clash` before trusting a label.** A clash means a higher threshold was predicted positive while a lower one was not, so the temperature range is ambiguous.
- **Sequences must be uppercase one-letter codes.** `X`, `B`, `Z`, `U` and `O` are accepted; `U`, `Z` and `O` are mapped to `X` before embedding, as upstream does.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **A GPU is strongly recommended.** ProtT5-XL is a 1.2-billion-parameter encoder run in float32 (about 5 GB of weights in memory). CPU runs work but are much slower.
- **Weights are fetched on first use.** The encoder is downloaded from Hugging Face (about 2.3 GB) and the classifiers come from a pinned checkout of the upstream repository.
- **Only the mean-embedding mode is wrapped.** Upstream's per-residue and per-segment prediction modes and its plots are not exposed.
- **Results are index-aligned with the input.** Each prediction corresponds to the input sequence at the same position.
