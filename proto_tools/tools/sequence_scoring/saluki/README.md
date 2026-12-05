<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/saluki"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Saluki

> [!NOTE]
> **License:** Saluki uses Apache-2.0 for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/calico/basenji/blob/06ce5d387e20b47184d05433b3983163c5f923cd/LICENSE) and [model weights license](https://doi.org/10.5281/zenodo.6326409) for full terms.

## Overview

[Saluki](https://github.com/calico/basenji/tree/master/manuscripts/saluki) from [Calico](https://www.calicolabs.com/) predicts how fast a mammalian mRNA is degraded. Given a mature transcript with its coding region and exon junctions, it predicts the transcript's half-life, with one model head trained on human and one on mouse measurements.

## Background

An mRNA's half-life depends largely on its own sequence: AU-rich elements and microRNA sites in the 3' UTR, codon usage in the coding sequence, and exon junctions, which deposit exon junction complexes during splicing, all change how quickly it decays. [Agarwal and Kelley (2022)](https://doi.org/10.1186/s13059-022-02811-x) compiled half-lives of thousands of human and mouse genes measured in dozens of experiments, summarized each gene by the first principal component of its standardized log half-lives, and trained Saluki, a convolutional and recurrent (GRU) network, to predict that value from the transcript. Saluki reads six tracks: one-hot nucleotides, a codon-frame track marking the first nucleotide of each codon, and a splice track marking each exon end.

The models were trained with 10-fold cross-validation over genes and 5 random initializations per fold, giving 50 models (`f0_c0` to `f9_c4`). Each has a human (`model0`) and a mouse (`model1`) checkpoint.

### Learning Resources

- [Basenji Saluki manuscript page](https://github.com/calico/basenji/tree/master/manuscripts/saluki) (Calico) - training parameters and the `saluki_*.py` scripts.
- [saluki_paper](https://github.com/vagarwal87/saluki_paper) (Agarwal) - code reproducing the paper's figures.
- [Zenodo 6326409](https://doi.org/10.5281/zenodo.6326409) - trained models, TFRecords and half-life compilations.

## Tools

### Saluki mRNA Half-Life (`saluki-half-life`)

Predicts the half-life of each transcript as the mean over the selected models, and also returns each model's prediction.

#### Applications

Use this to rank transcripts or designed mRNAs by predicted stability, to score how UTR or synonymous codon edits change it, or as a stability oracle when designing 3' UTRs and coding sequences.

#### Usage Tips

- **Give the mature mRNA and its annotation.** `sequence` is the spliced transcript, 5' to 3'. `cds_start` and `cds_end` are 1-indexed and inclusive, from the first nucleotide of the start codon to the last nucleotide of the last sense codon; leave the stop codon out, as GENCODE CDS features and the training data do. `exon_ends` are the 1-indexed last nucleotides of the exons; the training data also marks the final exon, so include the transcript's last position. Leave the CDS or exon ends empty for non-coding or single-exon inputs.
- **Units are relative.** `half_life` is in the training target's units, a standardized log half-life with mean 0 and unit variance across genes; higher is more stable. Compare predictions with each other, not with half-lives in hours.
- **Long transcripts keep their 3' end.** The model reads 12,288 nt. Shorter transcripts are zero-padded at the 3' end, and longer ones keep the last 12,288 nt, as upstream does.
- **Choose held-out models for evaluation.** `model_checkpoint="ensemble"` averages all 50 models. To score genes from the training set without leakage, use the five models of the fold that held them out (`f{fold}_c0` to `f{fold}_c4`); the fold assignments are in the Zenodo TFRecord directories.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Saluki tool in this toolkit (`saluki-half-life`).

- **Runs on CPU.** The environment installs the CPU build of TensorFlow 2.15. Each model file is about 2 MB; the worker builds the network once and swaps in each model's weights.
- **basenji is pinned and installed from source.** The network is built with calico/basenji's `rnann.RnaNN` at commit `06ce5d38`. basenji's modules have no `__init__.py`, so the environment adds the source tree to the venv with a `.pth` entry, the equivalent of upstream's `python setup.py develop`.
- **Only the models are downloaded.** The models ship only inside Zenodo record 6326409's 18.75 GB `datasets.zip`. Setup reads just the 150 needed files (about 208 MB) from it with HTTP range requests and verifies each against `standalone/weights_sha256.txt`. If you already have the archive, unzip `datasets/deeplearning/train_gru/f*_c*/train/{model0_best.h5,model1_best.h5,params.json}` into the weights cache as `<fold>/<file>` and setup will use them.
