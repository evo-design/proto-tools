<a href="https://bio-pro.mintlify.app/tools/epitope-prediction/absolut"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Absolut!

> [!NOTE]
> **License:** Absolut! is licensed under Custom (Inven2 Non-Commercial Use License) and has restrictions around commercial use. Please refer to [the license](https://github.com/csi-greifflab/Absolut) for full terms.
>
> Use is limited to teaching and research by non-profit organizations, and the software may not be distributed outside the licensee's organization. proto-tools never downloads or ships Absolut!; see [SETUP.md](SETUP.md) to stage your own copy.

## Overview

[Absolut!](https://github.com/csi-greifflab/Absolut), from the Greiff lab at the University of Oslo, is a simulator of antibody-antigen binding on a 3D lattice. Given a CDR-H3 sequence and one of its library antigens, it returns the exact lowest binding energy, the binding pose and the window of the CDR-H3 that binds. Because every sequence gets a deterministic answer, it is a complete ground-truth oracle for benchmarking antibody design and specificity models.

## Background

Antibodies bind antigens mostly through the CDR-H3 loop, but physics-based docking is too slow to score millions of candidate sequences. Absolut! ([Robert et al., 2022](https://doi.org/10.1038/s43588-022-00372-4)) discretizes each antigen from a PDB structure onto a cubic lattice and threads every 11-residue window of a CDR-H3 through all self-avoiding lattice paths that contact the antigen, scoring each pose with [Miyazawa-Jernigan](https://doi.org/10.1006/jmbi.1996.0114) residue contact energies. The lowest-energy pose of the best window defines the CDR-H3's binding energy, pose and epitope.

The library holds about 160 antigens derived from PDB structures. Enumerating the lattice poses around an antigen takes 12 to 50 hours, so the authors publish the precomputed structure files; with those staged, a call takes seconds per hundred sequences. Energies are relative and lattice-specific: they rank sequences against one antigen and are not affinities.

### Learning Resources

- [Absolut! README and tutorials](https://github.com/csi-greifflab/Absolut) (Greiff lab) - command-line usage, file formats and the 7-minute tutorial videos.

## Tools

### Absolut! Binding (`absolut-binding`)

Binds CDR-H3 sequences to one library antigen and returns, per sequence, the best window, its energy and optimal poses, plus every window's energy.

#### Applications

Use it as an exact reward or filter when designing CDR-H3s against a lattice antigen, to label synthetic binder and non-binder sets, or to test whether a model's predicted binders really bind in the simulated world.

#### Usage Tips

- **`antigen` must be a library ID with its Structures file staged.** IDs look like `1FBI_X` (`AbsolutNoLib listAntigens` prints all of them). The tool refuses to run when the antigen's precomputed Structures file is missing rather than letting Absolut! recompute it for many hours; the error names the file and its download URL.
- **CDR-H3s need at least 11 residues.** Absolut! skips shorter sequences, so they are rejected at input validation. Each sequence of length L yields L - 10 windows.
- **The first call per antigen takes about a minute.** It builds Absolut!'s interaction caches (about 200 MB per antigen) in the managed weights cache; later calls reuse them.
- **Lower `binding_energy` is tighter binding.** Compare energies only within one antigen. The Absolut! datasets define binders as the best 1% of murine CDR-H3s for each antigen.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Absolut! tool in this toolkit (`absolut-binding`).

- **Gated software, local only.** The Inven2 license forbids distribution outside the licensee's organization, so the tool is registered `local_only` and never runs on a remote worker. Stage a compiled `AbsolutNoLib` or the source (compiled during env setup) and the Structures files as described in [SETUP.md](SETUP.md). A missing install skips cleanly; a path that is set but wrong fails fast.
- **CPU only and deterministic.** Absolut! is a C++ program with no GPU path. Results do not depend on `num_threads`, and the tool is cacheable with no seed.
