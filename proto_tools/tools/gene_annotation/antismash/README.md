<a href="https://bio-pro.mintlify.app/tools/gene-annotation/antismash"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# antiSMASH

> [!NOTE]
> **License:** antiSMASH has an AGPL-3.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/antismash/antismash/blob/master/LICENSE.txt) for full terms.

## Overview

[antiSMASH](https://github.com/antismash/antismash), from the Weber group at DTU Biosustain and the Medema group at Wageningen University, finds biosynthetic gene clusters (BGCs) in microbial DNA. It predicts genes, searches them with profile HMMs for the core enzymes of each known cluster class (polyketide synthases, nonribosomal peptide synthetases, terpene synthases, RiPP precursors and about a hundred more), and reports each cluster region with its type, core genes and closest characterized clusters in MIBiG.

## Background

Bacteria and fungi make specialized metabolites (antibiotics, pigments, siderophores) with enzymes encoded side by side in BGCs. antiSMASH ([Blin et al., 2025](https://doi.org/10.1093/nar/gkaf334)) encodes each cluster class as a detection rule over HMM hits, e.g. a type II PKS needs a ketosynthase and a chain-length factor. A rule hit plus its neighbourhood is a protocluster, and overlapping protoclusters merge into a region. KnownClusterBlast then compares the region's proteins with the [MIBiG](https://mibig.secondarymetabolites.org/) repository of experimentally characterized clusters and ranks references by the fraction of their genes that have a hit.

This toolkit pins antiSMASH 8.0.4 with Pfam 35.0, ClusterBlast 4.0 and the MIBiG 4.0-based KnownClusterBlast database.

### Learning Resources

- [antiSMASH documentation](https://docs.antismash.secondarymetabolites.org/) (antiSMASH team) - the detection rules, the cluster types and how to read the results.
- [MIBiG](https://mibig.secondarymetabolites.org/) (MIBiG consortium) - the reference clusters KnownClusterBlast compares against.

## Tools

### antiSMASH Regions (`antismash-regions`)

Detects BGC regions in each bacterial DNA sequence. Each region lists its cluster types, 1-indexed coordinates, whether it touches a sequence end, the protoclusters that form it, its core (biosynthetic) genes and, with KnownClusterBlast on, the MIBiG clusters it resembles with their percent similarity.

#### Applications

Use this to check that a designed or mined cluster is recognized as the intended class (for example a carotenoid cluster called `terpene` with its phytoene synthase and lycopene cyclase as core genes), to see which characterized cluster it most resembles, or to survey the BGCs of a contig or genome. It complements single-profile searches such as [`pyhmmer-hmmscan`](https://bio-pro.mintlify.app/tools/gene-annotation/pyhmmer) by applying antiSMASH's class rules to the whole locus.

#### Usage Tips

- **Provision the databases once.** Runs need the `antismash-databases` dataset (about 1.2 GB to download, 9-10 GB built): `from proto_tools.tools.gene_annotation.antismash import provision_antismash_databases; provision_antismash_databases()`.
- **`similarity` is gene coverage of the reference**, the percent of the MIBiG cluster's genes with a hit in the region, not sequence identity. A small reference cluster can reach 100% from a partial match.
- **`contig_edge=True` means the region runs into a sequence end** and may be truncated; give whole loci with some flank when the full cluster matters.
- **`strictness`** picks the rule set: `strict` keeps well-defined classes only, `loose` adds rules for poorly characterized clusters that raise false positives.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every antiSMASH tool in this toolkit (`antismash-regions`).

- **Runs on CPU only.** antiSMASH 8.0.4 is installed from bioconda with HMMER, DIAMOND, BLAST+ and prodigal. `num_threads=0` uses every CPU the process may run on.
- **Bacterial records with prodigal gene calls.** Each sequence runs as a bacterial record (`--taxon bacteria --genefinding-tool prodigal`); sequences under 1000 nt are rejected because antiSMASH skips them.
- **Detection only.** antiSMASH runs with `--minimal`: rule-based detection and, when enabled, KnownClusterBlast. Class-specific analyses (NRPS/PKS domain specificity, RiPP precursor prediction) and the HTML report are off.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order**, and core-gene locus tags are `<sequence_id>_<n>` for the n-th gene prodigal called (antiSMASH's own `ctg<k>_<n>` renamed).
