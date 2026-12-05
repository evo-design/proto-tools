<a href="https://bio-pro.mintlify.app/tools/gene-annotation/cctyper"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# CRISPRCasTyper

> [!NOTE]
> **License:** CRISPRCasTyper is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/Russel88/CRISPRCasTyper/blob/master/LICENSE) for full terms.

## Overview

[CRISPRCasTyper](https://github.com/Russel88/CRISPRCasTyper) (cctyper), from the Sørensen lab at the University of Copenhagen, finds Cas operons and CRISPR arrays in DNA and predicts their subtype. It types operons from their Cas genes and arrays from their consensus repeat, then joins nearby operons and arrays into CRISPR-Cas loci with a consensus subtype.

## Background

CRISPR-Cas systems fall into two classes, six types and 33 subtypes in the 2020 classification, defined by their signature effector and accessory genes ([Makarova et al., 2020](https://doi.org/10.1038/s41579-019-0299-x)). CRISPRCasTyper ([Russel et al., 2020](https://doi.org/10.1089/crispr.2020.0059)) searches predicted proteins with a large set of Cas HMMs, groups hits into operons, and scores each operon against every subtype's gene content. CRISPR arrays are found from their direct repeats, and a k-mer XGBoost model trained on repeats of known subtype assigns each array's consensus repeat to a subtype, so arrays without nearby Cas genes are typed too.

This toolkit pins CRISPRCasTyper 1.9.0, which covers 50 subtypes and variants and runs pyrodigal-gv, pyhmmer and diced inside Python.

## Tools

### CRISPRCasTyper Loci (`cctyper-loci`)

Types each DNA sequence on its own. Each result lists the CRISPR-Cas loci (operon plus arrays, with the consensus subtype), every Cas operon (with its Cas genes, 1-indexed CDS coordinates and hit statistics), and every CRISPR array (consensus repeat, repeat-based subtype, trust flag and spacers). Calls CRISPRCasTyper marks as putative are kept and flagged with `putative=True`.

#### Applications

Use this to check that a designed locus is typed as intended (for example a type II-A locus with cas9, cas1, cas2 and csn2 plus an array of II-A repeats), to type the CRISPR-Cas systems of a contig or genome, or to check that an array's repeats match a subtype. It complements [`defensefinder-systems`](https://bio-pro.mintlify.app/tools/gene-annotation/defensefinder), whose CasFinder models give an independent call, and [`minced`](https://bio-pro.mintlify.app/tools/gene-annotation/minced), which finds arrays without typing them.

#### Usage Tips

- **`prodigal_mode` defaults to `meta`,** unlike the upstream CLI's `single`, because single-genome gene calling needs at least 20 kb to train. Use `single` for complete genomes or long contigs; shorter sequences are rejected in that mode.
- **Read the locus call from `loci[].prediction`** and the operon-only call from `cas_operons[].prediction`. An operon can be `Hybrid(...)`, `Ambiguous` or `False`; the last two are listed with `putative=True`.
- **Give whole loci with flanks.** Genes truncated at the sequence ends may be lost, which lowers the interference and adaptation completeness.
- **A sequence with no predicted genes gets no search at all,** as upstream exits before array detection; an array-only sequence needs some flanking coding sequence.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Runs on CPU only.** CRISPRCasTyper is installed from PyPI with its bundled database; there is no separate download. `num_threads=0` uses every CPU the process may run on.
- **Patched for inputs without Cas genes.** cctyper 1.9.0 crashes when no protein hits a Cas HMM, before it looks for CRISPR arrays. `setup.sh` applies the two code hunks of upstream [PR #75](https://github.com/Russel88/CRISPRCasTyper/pull/75), so such sequences return no operons and still get array detection.
- **Repeat matching near operons uses the bundled myers-batch search,** pinned so a BLAST+ on `PATH` cannot change results.
- **cctyper runs with `PYTHONHASHSEED=0`.** Upstream's array IDs otherwise depend on Python hash randomization, so the same input could give `seq_0-16_3` on one run and `seq_0-16_4` on the next.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order**; operon IDs are `<sequence_id>@<n>`.
