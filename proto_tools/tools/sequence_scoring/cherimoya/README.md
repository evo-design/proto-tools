<a href="https://proto.evodesign.org/docs/tools/sequence-scoring/cherimoya"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Cherimoya

![Cherimoya](https://proto-bio.github.io/proto-assets/images/tool/cherimoya/hero.png)

> [!NOTE]
> **License:** Cherimoya uses MIT for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/jmschrei/cherimoya/blob/main/LICENSE) and [model weights license](https://huggingface.co/programmable-genomics/CATv1/blob/main/LICENSE) for full terms.

## Overview

Cherimoya is a compact sequence-to-function model from the [Programmable Genomics Laboratory](https://github.com/jmschrei/cherimoya) that predicts base-resolution chromatin accessibility or protein binding from DNA sequence. This toolkit runs two collections, one model per ENCODE experiment with five folds each: CATv1 (1,518 DNase-seq and ATAC-seq experiments) and BATv1 (3,429 ChIP-seq experiments), and lets you search them, score and profile sequences, and take gradients for design.

## Background

Cherimoya ([Ramirez et al., 2026](https://doi.org/10.5281/zenodo.21535161)) adapts the BPNet/ChromBPNet architecture into a residual convolutional network of about 614,000 parameters. It takes one-hot DNA of 2,114 bp and predicts two quantities over the central 1,000 bp: a profile head (the shape of the read distribution, one value per base) and a count head (ln of the total reads plus one). Multiplying the softmaxed profile by the expected total gives predicted reads per base.

CATv1 is the Cherimoya Accessibility aTlas, v1: models trained on 1,149 DNase-seq and 369 ATAC-seq experiments from the [ENCODE Project](https://doi.org/10.1038/s41586-020-2493-4), on GRCh38, across 407 biosamples. Each experiment has five models, one per chromosome-held-out cross-validation fold. A model reflects only the assay and biosample of the experiment it was trained on, so pick experiments with `cherimoya-catalog` rather than by cell type name alone.

BATv1 is the Cherimoya Binding ATlas, v1: smaller models (about 46,000 parameters) trained on 3,429 ENCODE ChIP-seq experiments of 1,139 transcription factors and other DNA-associated proteins across 183 biosamples, with the same five folds. Each predicts a strand-specific profile from the sequence and the experiment's control track. This toolkit runs them with an all-zero control, as the release recommends for sequence-only predictions, and sums the two strands, so every tool returns the same shapes for both collections. A model reflects one target in one biosample; search BATv1 with the `target` filter.

### Learning Resources

- [Cherimoya: a lightweight genomic sequence-to-function model built for large-scale design and understanding](https://genomicsxai.github.io/blogs/2026-011/) (Genomics x AI) - the announcement post introducing the model, the CATv1 atlas, and the design workflows they are built for.
- [jmschrei/cherimoya](https://github.com/jmschrei/cherimoya) (Programmable Genomics Laboratory) - the reference implementation, with the model code and training scripts.
- [CATv1 model weights](https://huggingface.co/programmable-genomics/CATv1) (Hugging Face) - the released accessibility checkpoints this toolkit loads, one per ENCODE experiment and fold.
- [BATv1 model weights](https://huggingface.co/programmable-genomics/BATv1) (Hugging Face) - the released ChIP-seq checkpoints, with the metadata and quality flags behind the bundled catalog.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### Cherimoya Catalog (`cherimoya-catalog`)

Searches the experiments in a collection by biosample, ChIP-seq target, assay, biosample classification, accession, and validation performance, and marks one default experiment per (assay, biosample) in CATv1.

#### Applications

Use this tool to find which ENCODE experiments have models for a cell type or tissue, or for a transcription factor in a cell type, before scoring, to choose between several experiments of the same biosample, and to look up the assay, target and biosample behind an accession.

### Cherimoya Score (`cherimoya-score`)

Predicts total accessibility or binding for DNA sequences with one or more models and returns log counts over the 1,000 bp output window, plus expected reads inside a target range when one is given.

#### Applications

Use this tool to rank regulatory element designs by predicted DNase-seq or ATAC-seq signal in a chosen biosample, or by predicted ChIP-seq signal of a transcription factor, compare a sequence across many cell types or factors at once, or screen candidates before profiling them.

### Cherimoya Predict (`cherimoya-predict`)

Predicts a base-resolution accessibility or binding profile over the 1,000 bp output window for each sequence and model.

#### Applications

Use this tool to see where accessibility or a factor's binding falls within an element, compare the profile shape between cell types, or plot predicted signal next to measured tracks.

### Cherimoya Gradient (`cherimoya-gradient`)

Reports Cherimoya's predicted read counts for one or more models and, by default, each one's own gradient with respect to batched relaxed DNA logits. Two quantities are available: `log_counts` over the full output window and `log_target_counts` inside the configured target span.

#### Applications

Use this tool inside gradient-based DNA design loops, for example to raise accessibility in one biosample while lowering it in others, or to add or remove a transcription factor's predicted binding (BATv1): request a term per model, then compose a goal per term. It is designed for optimizer calls rather than final biological validation.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
