<a href="https://proto.evodesign.org/docs/tools/structure-prediction/mol1"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Mol-1

![Mol-1](https://proto-bio.github.io/proto-assets/images/tool/mol1/hero.png)

> [!NOTE]
> **License:** Mol-1 is open source and free for academic and commercial use under an Apache-2.0 license. Please refer to [the license](https://github.com/molence/Mol-1/blob/main/LICENSE) for full terms.

## Overview

[Mol-1](https://github.com/molence/Mol-1) is Molence Bio's all-atom model for predicting biomolecular complexes containing proteins, DNA, RNA, and ligands. This toolkit exposes structure prediction with optional protein alignments and returns one ranked structure per complex with confidence metrics.

## Background

Mol-1 ([Molence Bio, 2026](https://github.com/molence/Mol-1/blob/main/assets/report.pdf)) jointly predicts the coordinates of interacting molecular components. Its implementation derives substantially from Protenix, as documented in the upstream [third-party notices](https://github.com/molence/Mol-1/blob/main/THIRD_PARTY_NOTICES.md). The model refines representations of the input through recycling, then samples atomic coordinates with a diffusion process. Several candidate structures can be generated from the same complex and ranked by the model's confidence.

Protein multiple-sequence alignments (MSAs) add evolutionary information to the input. The returned confidence measures describe complementary aspects of a prediction: pLDDT estimates local reliability, pTM summarizes overall structural confidence, ipTM summarizes interface confidence, and global predicted distance error (gPDE) measures uncertainty in relative placement. Use these measures to prioritize structural hypotheses for downstream checks and experiments.

### Learning Resources

- [Mol-1 technical report](https://github.com/molence/Mol-1/blob/main/assets/report.pdf) (Molence Bio) - model background and evaluations across antibody-antigen, protein-ligand, peptide, and molecular-glue complexes.
- [Confidence output reference](https://github.com/molence/Mol-1/blob/main/docs/output_format.md) (Molence Bio) - score definitions, scales, and token-level confidence indexing.
- [Inference memory guide](https://github.com/molence/Mol-1/blob/main/docs/inference_memory.md) (Molence Bio) - measured memory use and the effects of chunking.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### Mol-1 Structure Prediction (`mol1-prediction`)

`run_mol1_prediction` accepts `Mol1Input` and an optional `Mol1Config`, and returns `Mol1Output` containing the highest-ranked `Structure` for each input complex. Each structure carries `Mol1Metrics`.

#### Applications

Predict protein assemblies, protein-nucleic-acid interactions, and ligand binding poses within mixed molecular complexes. The shared `Complex` and `Chain` inputs also support residue modifications, allowing modified polymers to be modeled alongside their interaction partners.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th><code>mol1-prediction</code></th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center" nowrap>✓ reference, colabfold</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center" nowrap>✓ reference, colabfold</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center" nowrap>✓ colabfold</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
