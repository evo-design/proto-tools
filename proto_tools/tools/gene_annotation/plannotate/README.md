<a href="https://bio-pro.mintlify.app/tools/gene-annotation/plannotate"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# pLannotate

> [!NOTE]
> **License:** pLannotate has a GPL-3.0 license and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/mmcguffi/pLannotate/blob/v2.0.0/LICENSE) for full terms.

## Overview

[pLannotate](https://github.com/mmcguffi/pLannotate), from the [Barrick Lab](https://barricklab.org/) at UT Austin, annotates engineered plasmids and other engineered DNA. It finds the promoters, coding sequences, origins of replication, selection markers, tags and non-coding RNAs in a sequence by searching curated feature databases, and returns one resolved feature map per sequence.

## Background

Plasmids are assembled from a small vocabulary of reused parts, so most of an engineered construct can be identified by near-exact matches to known features. pLannotate ([McGuffie & Barrick, 2021](https://doi.org/10.1093/nar/gkab374)) searches four sources: SnapGene's common-feature set with BLAST (nucleotide parts such as promoters, origins and resistance genes), [FPbase](https://www.fpbase.org/) fluorescent proteins and Swiss-Prot with DIAMOND (proteins, in translated search), and [Rfam](https://rfam.org/) with Infernal (structured RNAs). Overlapping hits are then ranked and filtered so each region gets the best-supported feature, and partial matches are flagged as fragments.

Circular sequences are searched as a doubled copy, so features that span the origin of a circular plasmid are recovered.

### Learning Resources

- [pLannotate web server](https://plannotate.barricklab.org/) (Barrick Lab) - an interactive version of the same annotation, with plasmid maps.
- [mmcguffi/pLannotate](https://github.com/mmcguffi/pLannotate) - the command-line options, the database configuration format and how to add custom feature databases.

## Tools

### pLannotate Plasmid Annotation (`plannotate-annotate`)

Annotates each input DNA sequence and returns its features with name, type, description, source database, 1-indexed coordinates, strand, percent identity, percent of the database feature matched and a fragment flag.

#### Applications

Use this to check what an engineered construct contains: that a designed plasmid carries an origin, a selection marker, the intended promoter and coding sequence, or that a cloning junction did not break a feature. Because it reports fragments and percent match, it also flags truncated or mutated parts. For non-engineered DNA, use a genome annotator; pLannotate only knows common engineering parts.

#### Usage Tips

- **Set `linear=True` for linear DNA.** The default treats each sequence as circular and finds origin-spanning features, which on a linear fragment would invent features across the ends. An origin-spanning feature has `start > end`.
- **`fast=True` skips Swiss-Prot and Rfam.** It is much faster but finds only SnapGene and FPbase features, so native proteins and RNA elements are missed.
- **`detailed=True` reports more, weaker features.** It keeps overlapping and lower-scoring hits that the default filtering removes, with more false positives.
- **Check `fragment` and `percent_match` before calling a part intact.** A hit with `fragment=True` covers only part of the database feature.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every pLannotate tool in this toolkit (`plannotate-annotate`).

- **Runs on CPU only.** pLannotate 2.0.0, BLAST+, DIAMOND and Infernal are installed from bioconda.
- **The database bundle is provisioned once.** The first setup downloads pLannotate's v2 bundle (~256 MB, SHA-256 checked) into the plannotate weights folder and unpacks it (~1.1 GB). Set `PROTO_PLANNOTATE_WEIGHTS_DIR` to keep it elsewhere.
- **The databases carry third-party terms.** The bundle combines SnapGene's common-feature set, FPbase, Swiss-Prot (CC-BY-4.0) and Rfam (CC0-1.0); review their terms before commercial use.
- **Sequences in one call are searched together.** pLannotate gives the same features as annotating each sequence alone, so results are cached per sequence.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order.**
