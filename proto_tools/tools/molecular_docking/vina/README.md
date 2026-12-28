<a href="https://proto.evodesign.org/docs/tools/molecular-docking/vina"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# AutoDock Vina

![AutoDock Vina](https://proto-bio.github.io/proto-assets/images/tool/vina/hero.png)

> [!NOTE]
> **License:** AutoDock Vina's own code is licensed under Apache-2.0, and it federates over bundled data sources and components, each under its own license terms.
>
> Bundled dependencies, each under its own license:
>
> - [Meeko](https://github.com/forlilab/Meeko/blob/develop/LICENSE): Custom (LGPL-2.1-or-later)
> - [RCSB Protein Data Bank fixture data](https://www.rcsb.org/pages/policies): CC0-1.0
>
> Review each source's terms before commercial use or redistribution.

## Overview

[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) predicts how a small molecule can bind within a specified region of a rigid receptor. This toolkit prepares receptor and ligand PDBQT models with Meeko, runs Vina or Vinardo scoring on CPU, and returns ranked poses with affinity scores, RMSD bounds, bond-correct SDF and PDBQT exports, and preparation provenance including residue-template assignments and ligand-minimization convergence.

## Background

AutoDock Vina ([Trott and Olson, 2010](https://doi.org/10.1002/jcc.21334)) combines a knowledge-inspired scoring function with iterated local search to explore ligand translations, orientations, and rotatable bonds inside a user-defined three-dimensional grid. Vina 1.2 ([Eberhardt et al., 2021](https://doi.org/10.1021/acs.jcim.1c00203)) added Python bindings, expanded atom typing, and support for the Vinardo scoring function ([Quiroga and Villarreal, 2016](https://doi.org/10.1371/journal.pone.0155183)).

Docking requires two distinct decisions: the chemical state of the molecules and the region to search. The receptor remains rigid, while Vina samples the ligand's movable torsions. Meeko ([Santos-Martins et al., 2025](https://doi.org/10.1021/acs.jcim.5c02271)) assigns AutoDock atom types and partial charges, writes PDBQT inputs, and reconstructs each predicted pose as an SDF record with the ligand's original bond orders.

The reported affinity is a docking score in kcal/mol. More negative scores rank more favorably within the same receptor, ligand, box, and scoring setup, but they are not calibrated experimental binding free energies. The RMSD lower and upper bounds measure each returned mode's distance from the best predicted mode. They are not RMSDs against a crystallographic reference pose. Docking is most useful for generating plausible binding hypotheses, enriching a virtual-screening shortlist, or comparing poses before higher-cost simulation or experimental validation.

The bundled receptor and reference-ligand fixtures are derived from chain A of RCSB PDB entry [1IEP](https://www.rcsb.org/structure/1IEP), the c-Abl/imatinib complex reported by [Nagar et al. (2002)](https://pubmed.ncbi.nlm.nih.gov/12154025/). RCSB PDB archive data is distributed under CC0-1.0.

### Learning Resources

- [AutoDock Vina documentation](https://autodock-vina.readthedocs.io/en/latest/) - official installation, docking, and scoring documentation.
- [AutoDock Vina repository](https://github.com/ccsb-scripps/AutoDock-Vina) - source code, releases, and issue tracker.
- [Meeko repository](https://github.com/forlilab/Meeko) - receptor and ligand preparation implementation used by this toolkit.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### AutoDock Vina Docking (`vina-docking`)

Prepares one rigid receptor and one or more small-molecule ligands, searches either an explicit box or a box derived from a coordinate-bearing reference ligand, and returns the ranked poses retained by Vina for each ligand. Bare SMILES strings and paths to `.smi` or `.sdf` files (optionally gzipped; each molecule becomes one ligand) are accepted, and a single ligand is normalized into a one-element list; the tool generates a seeded three-dimensional conformer per ligand before docking.

#### Applications

Use this tool for redocking a known ligand into an experimental receptor, proposing binding modes for analogs, screening a focused set of compounds against a defined pocket, or producing initial protein-ligand poses for molecular dynamics and free-energy workflows. It is also useful for checking whether a designed pocket can accommodate a candidate ligand without severe steric conflicts.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
