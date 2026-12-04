<a href="https://bio-pro.mintlify.app/tools/structure-scoring/tap"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# TAP

> [!NOTE]
> **License:** TAP uses BSD-3-Clause for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/oxpig/TAP/blob/master/LICENCE) and [model weights license](https://doi.org/10.5281/zenodo.7258553) for full terms.

## Overview

The Therapeutic Antibody Profiler (TAP), from the Oxford Protein Informatics Group, checks an antibody's variable region against five computational developability guidelines derived from clinical-stage therapeutics. Given paired VH/VL sequences, it models the Fv with ABodyBuilder2 and reports the total CDR length, surface hydrophobicity and charge patches near the CDRs, and the charge asymmetry between the chains, each with a green, amber or red flag.

## Background

Antibodies that fail in development often aggregate, are poorly expressed, or clear quickly, and these liabilities correlate with surface properties of the variable domains. TAP ([Raybould et al., 2019](https://doi.org/10.1073/pnas.1810576116)) computed five properties for every clinical-stage therapeutic's Fv model: total IMGT CDR length (L), patches of surface hydrophobicity (PSH), patches of positive and negative charge near the CDRs (PPC, PNC), and the structural Fv charge symmetry parameter (SFvCSP, the product of the VH and VL net charges). A value inside the therapeutics' distribution is flagged green, a value in the sparsely populated edge of that distribution amber, and a value beyond every therapeutic red. TAP 2 builds its models with ABodyBuilder2 ([Abanades et al., 2023](https://doi.org/10.1038/s42003-023-04927-7)) and its thresholds were recalibrated on 934 post-Phase-I therapeutics.

## Tools

### TAP Developability Profile (`tap-developability`)

Profiles paired antibodies and returns TAP's five guideline values, their flags, the CDR-H3 length and the IMGT CDR sequences.

#### Applications

Filter or rank designed antibodies for developability before expression, or check that an engineered variant does not leave the range of approved therapeutics.

#### Usage Tips

- **Give paired variable regions.** TAP needs both a VH and a VL; constant regions should be trimmed. Nanobodies are not supported.
- **Flags summarize the guidelines.** `num_red_flags` and `num_amber_flags` count the flagged guidelines; PSH and the CDR length are flagged at both extremes, PPC and PNC when high, and SFvCSP when strongly negative.
- **Keep the default hydrophobicity scale for flags.** TAP's thresholds were calibrated with Kyte & Doolittle; other scales change PSH but are flagged against the same thresholds.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **CPU only, about a minute per antibody.** Each profile builds and refines an ABodyBuilder2 model on one CPU thread before computing the guidelines.
- **Weights.** The environment setup downloads the four ABodyBuilder2 networks (0.7 GB, Zenodo 7258553) once into the weights cache and verifies their checksums.
