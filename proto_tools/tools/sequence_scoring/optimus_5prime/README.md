<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/optimus-5prime"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Optimus 5-Prime

> [!NOTE]
> **License:** Optimus 5-Prime has a GPL-3.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/pjsample/human_5utr_modeling/blob/master/LICENSE) for full terms.

## Overview

Optimus 5-Prime is a set of convolutional neural networks from the Seelig lab at the University of Washington ([human_5utr_modeling](https://github.com/pjsample/human_5utr_modeling)) that predict how strongly a 5' untranslated region (UTR) loads ribosomes onto an mRNA. Given a UTR sequence, it returns a predicted mean ribosome load (MRL), the average number of ribosomes per transcript measured by polysome profiling.

## Background

In human cells the 5' UTR sets how efficiently translation starts: upstream start codons and open reading frames, strong secondary structure near the cap and the Kozak context around the start codon all change ribosome load. [Sample et al. (2019)](https://doi.org/10.1038/s41587-019-0164-5) measured MRL for hundreds of thousands of random and human-derived UTRs placed in front of eGFP in HEK293T cells and trained these CNNs on the measurements.

The models were trained on MRL standardized to zero mean and unit variance, and their raw output is in those standard units. The upstream evaluation converts predictions back to ribosomes by fitting a scaler to the observed MRL of each evaluation set, so there is no single fixed conversion; this wrapper returns the standardized prediction (`scaled_mrl`), which preserves the ranking of UTRs.

## Tools

### Optimus 5-Prime Mean Ribosome Load (`optimus-5prime-mrl`)

Scores each 5' UTR with one of the three published MRL models and returns its standardized predicted mean ribosome load.

#### Applications

Use this to rank candidate 5' UTRs for translation in mammalian cells, to estimate the effect of a variant by scoring the reference and alternate UTR, or as a learned translation oracle when designing UTRs.

#### Usage Tips

- **`model_checkpoint` sets the accepted length.** `main` (the Figure 2 model) and `retrained_main` (retrained on the full random library, used for Figure 4) read exactly 50 nt; `varying_length` reads 25 to 100 nt.
- **Give the UTR right up to the start codon.** The 50-nt library sat immediately upstream of the eGFP start codon, and the varying-length model pads short UTRs on the 5' side so their 3' end stays next to it. Do not include the ATG itself.
- **Compare scores, not absolute ribosome counts.** `scaled_mrl` is a z-score in the training set's units; higher means more ribosomes. Compare it across UTRs scored with the same checkpoint.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Optimus 5-Prime tool in this toolkit (`optimus-5prime-mrl`).

- **Runs on CPU.** The models are small Keras CNNs; scoring tens of thousands of UTRs takes seconds. They are loaded with TensorFlow 2.15's bundled Keras 2 in a Python 3.11 environment.
- **Trained in one context.** Predictions describe eGFP reporters in HEK293T cells with unmodified uridine; other cell types, coding sequences or modified nucleotides may behave differently.
