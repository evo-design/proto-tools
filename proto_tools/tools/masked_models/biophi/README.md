<a href="https://bio-pro.mintlify.app/tools/masked-models/biophi"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# BioPhi

> [!NOTE]
> **License:** BioPhi retrieves data from the OASis 9-mer peptide database (Zenodo 5164685), distributed under CC-BY-4.0. Attribution to the OASis 9-mer peptide database (Zenodo 5164685) is required when the data is redistributed. The client wrapper code is MIT-licensed. Please refer to [the data terms](https://doi.org/10.5281/zenodo.5164685) for full terms.

## Overview

[BioPhi](https://github.com/Merck/BioPhi), from Merck, is an antibody humanization and humanness platform. Its Sapiens method humanizes a VH/VL with a masked language model trained on human repertoires, and its OASis method scores humanness by how many of an antibody's 9-mer peptides are common in human antibody repertoires.

## Background

Therapeutic antibodies raised in animals can provoke anti-drug antibodies in patients, so their frameworks are mutated toward human sequences while the CDRs that bind antigen are kept. BioPhi ([Prihoda et al., 2022](https://doi.org/10.1080/19420862.2021.2020203)) replaces germline-grafting rules with two data-driven methods built on the [Observed Antibody Space](https://opig.stats.ox.ac.uk/webapps/oas/) (OAS). Sapiens is a RoBERTa-style masked model trained on 20 million human heavy and 19 million light chains; taking its most likely residue at every position and grafting the parental CDRs back gives a humanized sequence. OASis cuts a chain into overlapping 9-mers and counts each as human when it occurs in enough of the 231 human OAS subjects; OASis identity, the fraction of human 9-mers, correlated with clinical immunogenicity better than earlier humanness scores in the paper's benchmark.

## Tools

### BioPhi Sapiens Humanize (`biophi-sapiens-humanize`)

Humanizes each antibody's VH and/or VL with Sapiens and returns the humanized sequences with every mutation.

#### Applications

Propose a humanized starting point for a mouse or display-derived antibody, or compare a design's framework with what Sapiens considers human.

#### Usage Tips

- **Give variable regions only.** Chains are numbered with ANARCI; constant regions or linkers fail numbering.
- **`iterations` trades humanness for mutations.** One round (the BioPhi default) changes the least likely framework residues; more rounds find further mutations.
- **CDRs are kept by default.** `humanize_cdrs=True` lets Sapiens mutate them too; `backmutate_vernier=True` restores parental Vernier residues after grafting (not allowed together).

### BioPhi OASis Humanness (`biophi-oasis-humanness`)

Scores each antibody's OASis identity, OASis percentile and germline content, per chain and overall.

#### Applications

Use it as a humanness reward or filter when designing or humanizing antibodies, or to rank candidates by immunogenicity risk.

#### Usage Tips

- **`min_fraction_subjects` sets what counts as human.** BioPhi's presets are loose 0.01, relaxed 0.1 (default), medium 0.5 and strict 0.9; compare scores only at one threshold.
- **The percentile is relative to OAS antibodies of the same chain type** (or the VH/VL mean for a pair), as a fraction in [0, 1].

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every BioPhi tool in this toolkit (`biophi-sapiens-humanize`, `biophi-oasis-humanness`).

- **CPU only.** Sapiens is a small model that BioPhi runs on CPU, and OASis is a SQLite lookup, so both tools run with `device='cpu'`. Calls are deterministic and cacheable.
- **Large one-time download.** The environment setup downloads the OASis database (6 GB gzipped) once into the weights cache and decompresses it there (23 GB). The Sapiens weights come from Hugging Face on first use.
- **No multiprocessing pool.** BioPhi's command line opens a `multiprocessing.Pool()` sized to the machine's core count, which fails with "Too many open files" on large shared hosts. The tools call BioPhi's humanization and humanness functions directly in one worker instead.
