<a href="https://proto.evodesign.org/docs/tools/binder-design/freebindcraft"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# FreeBindCraft

![FreeBindCraft](https://proto-bio.github.io/proto-assets/images/tool/freebindcraft/hero.png)

> [!NOTE]
> **License:** FreeBindCraft uses Elastic-2.0 for code and CC-BY-4.0 for model weights and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/cytokineking/FreeBindCraft/blob/c1fcd0e52316a3e08058c1f15ad17725f69751d4/LICENSE) and [model weights license](https://github.com/google-deepmind/alphafold#model-parameters-license) for full terms.

## Overview

[FreeBindCraft](https://github.com/cytokineking/FreeBindCraft) is a PyRosetta-free fork of [BindCraft](https://github.com/martinpacesa/BindCraft), the de novo protein binder design pipeline from the Correia Lab at EPFL. It hallucinates a binder against a frozen target with AlphaFold2, refines it with ProteinMPNN, re-validates the complex, and scores the interface, replacing every PyRosetta step with an open-source equivalent (OpenMM, FreeSASA, sc-rs). The result is a single registered tool that returns accepted binders with their relaxed complexes and per-design metrics, with no PyRosetta license restriction so it can be hosted commercially.

## Background

BindCraft ([Pacesa et al., 2025](https://doi.org/10.1038/s41586-025-09429-6)) addresses the problem of generating protein binders against a target without high-throughput experimental screening or curated structural templates, reporting experimental success rates of 10 to 100 percent across diverse targets. FreeBindCraft preserves the identical AlphaFold2-hallucination and ProteinMPNN design logic (the hallucination losses, MPNN sampling, and AF2 validation are unchanged) while swapping out the proprietary scoring backend.

The pipeline chains four stages per design trajectory. First, an AlphaFold2 hallucination step initialises a binder of randomly sampled length adjacent to the frozen target and optimises the binder logits by gradient descent against a weighted sum of structural losses (per-residue pLDDT, intra-binder and inter-chain PAE, intra-binder and interface contact counts, interface pTM, a helicity bias, and a radius-of-gyration term). Second, the hallucinated backbone is handed to ProteinMPNN ([Dauparas et al., 2022](https://doi.org/10.1126/science.add2187)), which samples foldable sequences while optionally holding interface residues fixed. Third, each refined complex is re-predicted from scratch with AlphaFold2 multimer ([Jumper et al., 2021](https://doi.org/10.1038/s41586-021-03819-2)) as an independent validation. Fourth, the validated complex is relaxed and scored. Where BindCraft uses PyRosetta, FreeBindCraft uses an OpenMM-based relaxation protocol (PDBFixer cleanup, FASPR side-chain packing, implicit solvation) and computes interface metrics with FreeSASA, Biopython, and the [sc-rs](https://github.com/cytokineking/sc-rs) shape-complementarity binary.

### PyRosetta-free metrics

FreeBindCraft computes the AlphaFold2 confidence metrics (pLDDT, pTM, interface pTM, ipSAE, PAE) and the geometry-based interface metrics, namely shape complementarity (sc-rs), buried surface area and SASA fractions (FreeSASA), interface-residue counts, secondary-structure composition, hotspot/target/binder RMSDs, and pre- and post-relaxation clash counts (geometric, Biopython). Metrics that depend on Rosetta's energy function and lack an open-source equivalent (interface binding energy `dG`, `dG/dSASA`, `Binder_Energy_Score`, `PackStat`, and hydrogen-bond counts) are emitted upstream as placeholders only to satisfy default filters; this toolkit does **not** surface them, so every metric returned by `freebindcraft-design` is a real measurement.

### Learning Resources

- [cytokineking/FreeBindCraft](https://github.com/cytokineking/FreeBindCraft). The PyRosetta-free fork, its `--no-pyrosetta` install/runtime flag, and the technical overview of the open-source scoring replacements.
- [martinpacesa/BindCraft](https://github.com/martinpacesa/BindCraft) (Correia Lab, EPFL). The upstream BindCraft repository, command-line interface, and reference filter configurations.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### FreeBindCraft Binder Design (`freebindcraft-design`)

Designs one or more de novo protein binders against a user-supplied target. The tool takes a target structure together with the target chain identifiers, an optional hotspot residue list, and a binder length range, and runs the FreeBindCraft pipeline until either the requested number of accepted designs has been produced or the configured trajectory limit has been reached. The output carries each accepted binder as an amino-acid sequence, an OpenMM-relaxed target-binder complex `Structure` with per-residue pLDDT in the B-factor column, and the per-design PyRosetta-free metrics used by the filter check.

#### Applications

This tool is appropriate for de novo binder generation against a structurally characterised target where no curated antibody scaffold or pre-existing binder is available, and where a permissive license is required for hosting or commercial use. Representative applications include designing miniprotein binders against cell-surface receptors, generating binders that occlude a specific epitope or active site through hotspot targeting, and producing structurally diverse binder candidates for downstream therapeutic engineering.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td>Compiles dssp, FASPR and sc-rs from source. Creating the environment may take longer on this platform.</td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
