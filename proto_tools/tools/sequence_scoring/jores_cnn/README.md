<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/jores-cnn"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Jores CNN

> [!NOTE]
> **License:** Jores CNN uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/cartercompbio/EUGENe/blob/main/LICENSE) and [model weights license](https://zenodo.org/records/7140083) for full terms. The architectures are re-implemented from [EUGENe](https://github.com/cartercompbio/EUGENe); the checkpoints come from the EUGENe [Zenodo record 7140083](https://zenodo.org/records/7140083).

## Overview

Jores CNN scores 170 bp plant core promoters with the convolutional models that [EUGENe](https://github.com/cartercompbio/EUGENe) trained on the Jores et al. 2021 plant promoter STARR-seq data. It returns the predicted promoter strength (log2 STARR-seq enrichment) in tobacco leaves, in maize protoplasts, or in both systems pooled, so candidate promoters can be ranked or designed for strength in a plant system.

## Background

Jores et al. ([2021](https://doi.org/10.1038/s41477-021-00932-y)) measured the activity of the core promoters (-165 to +5 relative to the transcription start site) of nearly all genes of *Arabidopsis thaliana*, maize and sorghum with plant [STARR-seq](https://en.wikipedia.org/wiki/STARR-seq): each promoter drives a barcoded reporter, and the ratio of reporter RNA to DNA (the enrichment, reported on a log2 scale) measures its strength. The library was assayed transiently in *Nicotiana benthamiana* (tobacco) leaves and in maize protoplasts. Promoter strength depends on core elements such as the TATA box and on transcription-factor binding sites, and the two systems differ in which sites they respond to.

The EUGENe toolkit ([Klie et al., 2023](https://doi.org/10.1038/s43588-023-00544-w)) re-trained the Jores 2021 CNN and two other architectures on these data, five random initializations each, for the leaf data, the protoplast data, and both pooled into one target, and published the best model per system. Those three checkpoints are bundled here: an ssHybrid CNN-LSTM for tobacco leaf (held-out test Pearson r 0.84), and the Jores21CNN for maize protoplast (r 0.82) and for the pooled data (r 0.66), each chosen as the best of the 15 models for its system in EUGENe's benchmark.

## Tools

### Jores CNN Score (`jores_cnn-score`)

Predicts the log2 STARR-seq enrichment of each 170 bp plant core promoter in the assay system of the chosen checkpoint.

#### Applications

Use this tool to rank plant core promoter variants by predicted strength, screen designed promoters before cloning, or compare a promoter's predicted activity in tobacco leaf against maize protoplast to look for system-specific designs.

#### Usage Tips

- **`model_checkpoint` picks the assay system.** `leaf` (the default) predicts tobacco-leaf enrichment, `proto` maize-protoplast enrichment, and `combined` a single target trained on both systems pooled, which is less accurate than either single-system model. Call the tool once per system to compare them. You can also pass a path to your own EUGENe `Jores21CNN` or single-strand `Hybrid` checkpoint (170 bp input, one output); its architecture is read from the hyperparameters it saved, and a local path runs only locally.
- **Sequences must be exactly 170 bp,** matching the -165 to +5 window of the training library. The models only ever saw this window, without the reporter's flanking sequence; `N` is accepted and encodes as an all-zero column, as in EUGENe.
- **Outputs are raw log2 enrichments.** They are on the scale of the measured data for that system, so values from different checkpoints are not directly comparable in absolute terms.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Jores CNN tool in this toolkit (`jores_cnn-score`).

- **Small models; a GPU is optional.** The checkpoints are 5-20 MB of weights, and `device="cpu"` scores thousands of promoters in seconds.
- **Weights are provisioned automatically.** Environment setup downloads EUGENe's 554 MB jores21 bundle from Zenodo once, checks its SHA-256, extracts the three checkpoints into the managed model cache, and deletes the bundle.
- **`proto` and `combined` predictions are stochastic, as upstream.** EUGENe's Jores21CNN applies its first-block (`BiConv1D`) dropout even at inference, and the published checkpoints were benchmarked that way, so this toolkit keeps it: each forward pass is a random draw, reproducible with `seed`. Set `num_dropout_passes` to average several passes and reduce the noise. The `leaf` Hybrid has no such layer and is deterministic. The architectures are re-implemented here because the EUGENe release they were trained with pins torch < 2 and pytorch-lightning 1.5; they load the published `state_dict`s unchanged.

## References

- Klie, A. et al. Predictive analyses of regulatory sequences with EUGENe. *Nature Computational Science* 3, 946-956 (2023). DOI: [10.1038/s43588-023-00544-w](https://doi.org/10.1038/s43588-023-00544-w)
- Jores, T. et al. Synthetic promoter designs enabled by a comprehensive analysis of plant core promoters. *Nature Plants* 7, 842-855 (2021). DOI: [10.1038/s41477-021-00932-y](https://doi.org/10.1038/s41477-021-00932-y)
- EUGENe paper data and trained models: [Zenodo record 7140083](https://doi.org/10.5281/zenodo.7140083)
