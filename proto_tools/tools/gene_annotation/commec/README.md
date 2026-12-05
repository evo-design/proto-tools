<a href="https://bio-pro.mintlify.app/tools/gene-annotation/commec"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Common Mechanism

> [!NOTE]
> **License:** Common Mechanism retrieves data from the Common Mechanism screening databases (databases.commec.io), distributed under terms unstated by IBBIS. The client wrapper code is MIT-licensed. Please refer to [the data terms](https://databases.commec.io/latest.json) for full terms.

## Overview

The [Common Mechanism](https://github.com/ibbis-bio/common-mechanism) (commec), from the International Biosecurity and Biosafety Initiative for Science (IBBIS), is a free, open-source screen for synthetic DNA. Given DNA sequences, it reports whether each one encodes toxins, virulence factors or sequences best matching regulated pathogens, and whether common benign parts clear those matches, as a per-sequence Pass, Warning or Flag verdict with the hits behind it.

## Background

Gene-synthesis providers screen orders so that sequences of concern, such as toxin genes or genome fragments of regulated agents, are not made without review. commec implements the screening workflow IBBIS proposes for this: a biorisk search with curated profile HMMs of toxins and virulence factors; best-match taxonomy searches (BLASTX against proteins, BLASTN against nucleotides) whose top hits are checked against national and international control lists such as the Australia Group list and the US Select Agents; and a low-concern search (HMMER, Infernal and BLASTN against housekeeping genes, common RNAs and widely used synthetic parts) that can clear a region otherwise flagged.

### Learning Resources

- [Common Mechanism documentation](https://github.com/ibbis-bio/common-mechanism/wiki) (IBBIS) - the screening steps, verdict logic, and interpretation of each status.
- [IBBIS Common Mechanism overview](https://ibbis.bio/our-work/common-mechanism/) (IBBIS) - why sequence screening matters and how commec fits customer and sequence screening.

## Tools

### Common Mechanism Screen (`commec-screen`)

Screens each DNA sequence and returns its overall `screen_status`, the status of each step (`biorisk`, `protein_taxonomy`, `nucleotide_taxonomy`, `low_concern`), commec's rationale, and every hit with its query region, E-value and step.

#### Applications

Use this as a biosafety gate on generated or designed DNA: run it on every output before synthesis or release, and route sequences with a `Flag` (or an unexplained `Warning`) to human review. It is also useful to audit a dataset of natural sequences for regulated content before training or sharing.

#### Usage Tips

- **Act on `screen_status`, not on individual hits.** A hit flagged by the taxonomy step can be cleared by the low-concern step, which shows as `Flag (Cleared)` or `Warning (Cleared)`; `flagged` is True only for an uncleared `Flag`.
- **`skip_taxonomy_search=True` is a fast pre-screen only.** It runs just the biorisk HMM step (status `Pass (Skipped Taxonomy)`), which misses non-toxin sequences from regulated organisms. Use the full screen for a release decision.
- **Short sequences are skipped.** commec reports `Skip (too short)` for queries below its minimum length rather than passing them.
- **A full screen is slow.** The BLASTX best-match search dominates the runtime; give it several CPUs (`num_threads`) and batch many sequences per call.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every commec tool in this toolkit (`commec-screen`).

- **Databases are provisioned once, separately.** The default `database="commec-databases"` is a registered dataset (biorisk 1.3, control_lists 1.1, best_match 1.0, low_concern 1.1; 7.1 GB download, SHA-256 checked) under the databases root (`PROTO_DATABASES_DIR`, else `PROTO_MODEL_CACHE/databases/`). Provision it with `python -c "import proto_tools.databases.entries; from proto_tools.databases.provision import provision; provision('commec-databases')"`; an unprovisioned call raises `MissingAssetError` with that hint. A directory built by `commec setup` also works as `database`.
- **Runs on CPU only.** commec 2.1.0 is installed from bioconda with BLAST+, HMMER and Infernal. `num_threads=0` uses every CPU the process may run on.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order** and screened in one commec run per call.
- **Verification covers the verdicts only.** Pass/fail decisions are verified against `commec.sif`; hit-level fields (positions, hit names) are untested because the benign controls produce no hits.
