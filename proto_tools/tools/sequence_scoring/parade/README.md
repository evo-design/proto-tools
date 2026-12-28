<a href="https://proto.evodesign.org/docs/tools/sequence-scoring/parade"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# PARADE

![PARADE](https://proto-bio.github.io/proto-assets/images/tool/parade/hero.png)

> [!NOTE]
> **License:** PARADE is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/autosome-ru/parade/blob/master/LICENSE) for full terms.

## Overview

PARADE (Prediction And RAtional DEsign of mRNA UTRs) is a LegNet convolutional model for predicting cell-type-specific untranslated-region (UTR) activity and 3' UTR mRNA stability. This toolkit scores 5'/3' UTR sequences across the PARADE cell-line panel and predicts RNA/gDNA stability, using the checkpoints published with the paper.

## Background

PARADE ([Khoroshkin et al., 2024](https://doi.org/10.1101/2024.12.31.630783)) is a generative framework for designing UTRs with tailored cell-type-specific activity. Its predictive core adapts the DREAM-challenge LegNet architecture, an EfficientNet-style convolutional network with squeeze-and-excite blocks that reads a one-hot UTR sequence plus a reading-frame positional channel and, for activity, broadcast cell-condition channels.

The activity models are trained per construct type (one for 5' UTRs and one for 3' UTRs) and condition on a panel of named cell lines (`c1` MDA-MB-231, `c2` HepG2, `c4` Jurkat, `c6` SW480, `c17` NALM6, and, for 3' UTRs only, `c13` PA-1), returning a predicted activity mass-center for each. A separate 3' UTR model predicts mRNA stability as an RNA/gDNA log-ratio. The featurization matches the upstream reference pipeline exactly, so predictions reproduce the published values.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### PARADE UTR Activity (`parade-activity`)

Predicts cell-type-specific activity for one or more 5' or 3' UTR sequences, returning one value per requested cell code.

#### Applications

Use this tool to rank UTR designs by predicted activity, screen candidate UTRs for a target cell line, or quantify the activity differential between cell types for cell-type-specific mRNA design.

### PARADE mRNA Stability (`parade-stability`)

Predicts 3' UTR mRNA stability as an RNA/gDNA log-ratio for one or more sequences; higher is more stable.

#### Applications

Use this tool to rank 3' UTR designs by predicted mRNA stability or to pair stability with cell-type-specific activity when selecting UTRs for downstream validation.

### PARADE UTR Activity Gradient (`parade-gradient`)

Reports each selected cell's predicted UTR activity and, by default, that cell's own gradient with respect to batched relaxed UTR logits.

#### Applications

Use this tool inside gradient-based UTR design loops (e.g. Fast SeqProp) to maximize activity in an on-target cell line while minimizing it in off-target cell lines. It is designed for optimizer calls rather than final biological validation.

### PARADE Stability Gradient (`parade-stability-gradient`)

Scores PARADE's predicted 3' UTR stability (the RNA/gDNA log-ratio, where higher means more stable) and returns its derivative with respect to a relaxed distribution over the UTR bases.

#### Applications

This is the differentiable form of `parade-stability`, intended as an objective inside a 3' UTR design loop: an optimizer holds a relaxed distribution over the UTR, asks for the gradient, and steps it toward sequences the model predicts will be more (or less) stable. Pair it with `parade-gradient` when a design needs both an activity profile and a stability target, treating the two as separate objectives.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.

## References

- Khoroshkin, M. et al. A generative framework for enhanced cell-type specificity in rationally designed mRNAs. *bioRxiv* (2024). DOI: [10.1101/2024.12.31.630783](https://doi.org/10.1101/2024.12.31.630783)
- PARADE repository: [autosome-ru/parade](https://github.com/autosome-ru/parade)
- LegNet architecture: Penzar, D. et al. LegNet: a best-in-class deep learning model for short DNA regulatory regions. *Bioinformatics* 39 (2023). DOI: [10.1093/bioinformatics/btad457](https://doi.org/10.1093/bioinformatics/btad457)
