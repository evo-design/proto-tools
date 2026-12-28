<a href="https://proto.evodesign.org/docs/tools/structure-scoring/ipsae"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# IPSAE

![IPSAE](https://proto-bio.github.io/proto-assets/images/tool/ipsae/hero.png)

> [!NOTE]
> **License:** IPSAE is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/DunbrackLab/IPSAE/blob/main/LICENSE) for full terms.

## Overview

[IPSAE](https://github.com/DunbrackLab/IPSAE) is a scoring program for protein-protein interfaces in cofolded complexes from the [Dunbrack Lab](https://dunbrack.fccc.edu/lab/) at the Fox Chase Cancer Center. It takes a predicted complex along with its per-residue confidence scores and the predicted aligned error (PAE) matrix and reports five complementary interface-quality scores for a selected binder-target chain pair. This toolkit runs IPSAE through a single registered tool that returns the ipSAE score together with pDockQ, pDockQ2, the local interaction score (LIS), and interface pTM.

## Background

IPSAE ([Dunbrack, 2025](https://doi.org/10.1101/2025.02.10.637595)) is a single program that computes five interface-quality scores for a cofolded protein complex from the structure together with its per-residue pLDDT and pairwise PAE matrix. The primary metric, ipSAE, recomputes an interface pTM-style score from PAE alone while replacing the chain-length-based reference distance with an adaptive reference distance derived from the size of the well-predicted interface. The published benchmark reports that ipSAE separates true and false complexes more efficiently than AlphaFold's interface pTM, in particular for domain-domain and domain-peptide interactions inside larger constructs that contain disordered or accessory regions.

Alongside ipSAE the program computes four additional interface-quality scores that the literature has converged on for cofolded complex assessment. The pDockQ2 score ([Zhu et al., 2023](https://doi.org/10.1093/bioinformatics/btad424)) estimates the quality of each interface in a multimer from interface pLDDT and PAE-derived signal. The pDockQ score ([Bryant et al., 2022](https://doi.org/10.1038/s41467-022-28865-w)) is an earlier variant that uses interface pLDDT and the logarithm of the number of contacts. The local interaction score ([Kim et al., 2024](https://doi.org/10.1101/2024.02.19.580970)) reports the fraction of interface residues with low mean cross-chain PAE. The interface pTM (`iptm_d0chn`) reports the original AlphaFold-style interface pTM recomputed from PAE with the chain-length reference distance.

### Learning Resources

- [DunbrackLab/IPSAE](https://github.com/DunbrackLab/IPSAE) (Dunbrack Lab, Fox Chase Cancer Center). Official repository and the source of the reference scoring script that this toolkit invokes.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### IPSAE Interface Scoring (`ipsae-scoring`)

Scores a cofolded protein complex by computing ipSAE, pDockQ2, LIS, pDockQ, and interface pTM for a designated binder chain against one or more target chains. The tool takes a `Structure` with per-residue pLDDT in the B-factor column and the PAE matrix attached at `structure.metrics["pae"]`, runs the IPSAE scoring program, and returns the headline scores together with a full per-chain-pair breakdown.

#### Applications

This tool is appropriate for ranking and filtering cofolded complexes from structure-prediction tools such as AlphaFold 3, Chai-1, Boltz, or Protenix. Representative applications include scoring candidate protein binders from a design pipeline, identifying the most promising poses in a multi-chain prediction ensemble, and any analysis that benefits from multiple complementary interface-quality scores in a single call rather than running several scoring programs in sequence.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
