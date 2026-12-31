<a href="https://proto.evodesign.org/docs/tools/structure-design/rfdiffusion3"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# RFdiffusion3

![RFdiffusion3](https://proto-bio.github.io/proto-assets/images/tool/rfdiffusion3/hero.png)

> [!NOTE]
> **License:** RFdiffusion3 is open source and free for academic and commercial use under a BSD-3-Clause license. Please refer to [the license](https://github.com/RosettaCommons/foundry/blob/production/LICENSE.md) for full terms.

## Overview

Released in 2025 by the [Baker Lab at the Institute for Protein Design](https://www.ipd.uw.edu/), RFdiffusion3 is an all-atom denoising-diffusion generative model for de novo protein design. Given constraints such as a target binding site, a structural motif, a small-molecule pocket, or a symmetry group, it generates novel protein structures together with compatible amino-acid sequences. It is the all-atom successor to RFdiffusion and addresses protein binders, nucleic-acid and small-molecule binders, enzymes, and symmetric assemblies within a single model.

## Background

RFdiffusion3 ([Butcher et al., 2025](https://doi.org/10.1101/2025.09.18.676967)) is a denoising-diffusion generative model trained to design protein structures at all-atom resolution under arbitrary spatial constraints. Starting from random noise, it iteratively denoises atomic coordinates toward a plausible protein while jointly refining the underlying amino-acid sequence. Training combines structures from the [Protein Data Bank](https://www.rcsb.org/) with multi-task conditioning, in which each training example is presented with a randomly generated design problem that constrains a sampled combination of motif tokens, atom subsets, residue identities, or sequence-index labels. The model is therefore trained jointly on binder design, motif scaffolding, inverse folding, sidechain placement, and prediction-style tasks under a single objective, and a single trained checkpoint supports every conditioning style at inference.

RFdiffusion3 is the successor to [RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8) (Watson et al., 2023), which diffused only over the backbone N, Cα, C, and O atoms and required [ProteinMPNN](https://doi.org/10.1126/science.add2187) as a separate sequence-design step. By denoising every atom and co-designing the sequence, RFdiffusion3 incorporates small-molecule pockets, hydrogen-bond donor and acceptor patterning, and explicit nucleotide and ligand context directly into the generative process. It is the structure-design model within the [Foundry](https://github.com/RosettaCommons/foundry) framework, which distributes it alongside [RoseTTAFold3](https://doi.org/10.1101/2025.08.14.670328) for structure prediction and [ProteinMPNN](https://proto.evodesign.org/docs/tools/inverse-folding/proteinmpnn) for inverse folding.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### RFdiffusion3 Structure Design (`rfdiffusion3-design`)

Generates new protein structures and sequences subject to specified constraints. Each design task is described by an `RFdiffusion3DesignSpec` containing an optional input structure, a contig string, and per-residue selectors that fix atomic coordinates, constrain sequence positions, or designate hotspot residues. The diffusion sampler returns N candidate structures per specification, each accompanied by its designed amino-acid sequence and the sampled contig.

#### Applications

This tool is appropriate for any task in which the output is a novel protein backbone together with a designed amino-acid sequence subject to spatial constraints. Representative applications include protein-binder design against a target hotspot, motif scaffolding around catalytic or epitope residues, enzyme design around a small-molecule active site, symmetric homo-oligomer assembly, and partial-diffusion diversification of an existing binder or backbone. RFdiffusion3 additionally supports nucleic-acid and small-molecule binder design within the same model and the same inference run, capabilities that the original RFdiffusion addressed only through separate model variants or task-specific extensions.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
