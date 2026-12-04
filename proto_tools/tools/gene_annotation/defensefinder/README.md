<a href="https://bio-pro.mintlify.app/tools/gene-annotation/defensefinder"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DefenseFinder

> [!NOTE]
> **License:** DefenseFinder uses GPL-3.0 for code and CC-BY-NC-SA-4.0 for model weights and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/mdmparis/defense-finder/blob/master/LICENSE) and [model weights license](https://github.com/macsy-models/CasFinder/blob/3.1.0/LICENSE) for full terms.

## Overview

[DefenseFinder](https://github.com/mdmparis/defense-finder), from the Bernheim lab at Institut Pasteur, systematically detects known anti-phage defense systems in prokaryotic sequences. Given DNA, it predicts the proteins, searches them with a curated library of profile HMMs, and applies per-system rules on gene content and spacing to report complete systems such as restriction-modification, CRISPR-Cas, CBASS, Gabija or Thoeris, with the genes that form each one.

## Background

Bacteria and archaea carry many distinct immune systems against phages, often clustered in defense islands. DefenseFinder ([Tesson et al., 2022](https://doi.org/10.1038/s41467-022-30269-9)) encodes each known system as a [MacSyFinder](https://github.com/gem-pasteur/macsyfinder) model ([Néron et al., 2023](https://doi.org/10.24072/pcjournal.250)): a set of mandatory and accessory components, each with its own HMM profile, plus rules on how many must co-occur and how far apart they may lie. A hit set that satisfies a model's rules is called a system. CRISPR-Cas systems are typed with the CasFinder models from [CRISPRCasFinder](https://doi.org/10.1093/nar/gky425).

This toolkit pins DefenseFinder 3.0.0 with defense-finder-models 3.1.0 and CasFinder 3.1.0.

### Learning Resources

- [DefenseFinder wiki](https://defensefinder.mdmlab.fr/wiki/) (Bernheim lab) - one page per defense system with its mechanism, components, and structures.
- [MacSyFinder documentation](https://macsyfinder.readthedocs.io/) (Institut Pasteur) - how system models, components and the output tables are defined.

## Tools

### DefenseFinder Systems (`defensefinder-systems`)

Detects defense systems in each DNA sequence. Each sequence is searched as one replicon, and the result lists each system's type, subtype and activity with its genes in order: profile name, 1-indexed CDS coordinates, strand, and hit statistics.

#### Applications

Use this to check that a designed or mined locus is recognized as the intended defense system (for example a Gabija locus with GajA and GajB), to annotate the defense islands of a contig or genome, or to screen sequences for CRISPR-Cas systems and their subtype. It complements single-profile searches such as [`pyhmmer-hmmsearch`](https://bio-pro.mintlify.app/tools/gene-annotation/pyhmmer) by requiring the full gene complement and arrangement a system's model specifies.

#### Usage Tips

- **A system call needs its whole model satisfied.** A lone defense gene, or a locus missing a mandatory component, gives no system, and proteins that match profiles without forming a system are not reported. What counts as complete is the model's rule, not the full operon: the CasFinder I-E model, for example, is satisfied by cas1 and cas2 alone, so check `genes` when the effector genes matter.
- **Give whole loci with flanks.** Proteins are predicted with pyrodigal (meta mode below 100 kb, as DefenseFinder does), so truncated genes at the sequence ends may be lost; include a few hundred bases of flank around the locus.
- **`antidefense="also"` adds the AntiDefenseFinder models** for phage- and plasmid-encoded anti-defense systems; their systems have `activity="Antidefense"`.
- **`use_gathering_cutoffs=False` is permissive.** It drops each profile's curated GA threshold and is meant for exploratory searches.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every DefenseFinder tool in this toolkit (`defensefinder-systems`).

- **Runs on CPU only.** DefenseFinder is installed from PyPI with HMMER 3.4 from bioconda. `num_threads=0` uses every CPU the process may run on.
- **Models are fixed at setup.** `setup.sh` downloads defense-finder-models 3.1.0 and CasFinder 3.1.0 (SHA-256 checked) into the defensefinder weights folder; runs skip DefenseFinder's online model-version check, so results do not change when upstream publishes new models.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order**, and protein IDs are `<sequence_id>_<n>` for the n-th predicted gene.
