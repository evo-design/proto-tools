<a href="https://proto.evodesign.org/docs/tools/sequence-alignment/mmseqs2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# MMseqs2

![MMseqs2](https://proto-bio.github.io/proto-assets/images/tool/mmseqs2/hero.png)

> [!NOTE]
> **License:** MMseqs2 is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/soedinglab/MMseqs2/blob/master/LICENSE.md) for full terms.

## Overview

[MMseqs2](https://github.com/soedinglab/MMseqs2) (Many-against-Many sequence searching) is an ultra-fast protein and nucleotide sequence search and clustering toolkit from the [Steinegger](https://steineggerlab.com/) and [Söding](https://www.mpinat.mpg.de/soeding) labs. It searches very large databases at speeds substantially beyond BLAST with comparable sensitivity, supports GPU acceleration on recent NVIDIA hardware, and powers the homology-search step of the ColabFold structure-prediction pipeline. The toolkit exposes protein search, nucleotide-genome search, clustering, and ColabFold-style MSA generation as four registered tools.

## Background

MMseqs2 ([Steinegger and Söding, 2017](https://doi.org/10.1038/nbt.3988)) implements sequence-similarity search and clustering through a cascaded prefilter-align approach. Short k-mer matches between the query and the database are located first, surviving candidates are scored with an ungapped extension, and final hits are realigned with gapped [Smith-Waterman](https://en.wikipedia.org/wiki/Smith%E2%80%93Waterman_algorithm) alignment. Clustering uses greedy [set cover](https://en.wikipedia.org/wiki/Set_cover_problem) over the alignment graph. The cascade reduces the search space by several orders of magnitude while retaining sensitivity comparable to BLAST, making analyses over databases with billions of sequences tractable on a single workstation.

The GPU build ([Kallenborn et al., 2025](https://doi.org/10.1038/s41592-025-02819-8)) accelerates the prefilter and alignment stages on NVIDIA Turing-generation or newer hardware. On top of the search engine, the ColabFold homology-search pipeline ([Mirdita et al., 2022](https://doi.org/10.1038/s41592-022-01488-1)) iterates MMseqs2 searches against clustered reference databases such as UniRef30 to produce the multiple sequence alignments that AlphaFold-class structure predictors consume. This toolkit exposes that pipeline as `mmseqs2-homology-search` in addition to the more general search and clustering operations.

### Learning Resources

- [soedinglab/MMseqs2](https://github.com/soedinglab/MMseqs2) (Söding and Steinegger labs). Official repository and the source of the `mmseqs` command-line program that this toolkit invokes.
- [MMseqs2 wiki](https://github.com/soedinglab/MMseqs2/wiki) (Söding and Steinegger labs). The reference wiki for the command-line surface, including the workflow modules that the four registered tools wrap.
- [ColabFold homology-search documentation](https://github.com/sokrypton/ColabFold/wiki) (Steinegger and Ovchinnikov labs). Walks through the iterative MSA pipeline that `mmseqs2-homology-search` runs internally.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### MMseqs2 Protein Search (`mmseqs2-search-proteins`)

Performs `mmseqs easy-search` of one or more protein query sequences against either a user-supplied target database or an inline list of target proteins. Returns the alignment hits per query, each with target identifier, percent identity, and E-value. The local execution mode runs on CPU by default and supports an opt-in GPU mode for searches against a prebuilt database with a GPU-padded index.

#### Applications

This tool is appropriate for ad-hoc protein homology search at scale, ranking hits against a custom reference database, identifying functional homologs across a sequenced library, and any analysis in which the BLAST-style hit table is the deliverable. The MMseqs2 sensitivity model finds remote homologs that fall well below the sequence-identity range where standard BLAST searches lose signal.

### MMseqs2 Genome Search (`mmseqs2-search-genomes`)

Performs the full MMseqs2 nucleotide search pipeline against either a user-supplied target database or an inline list of target genomes. The tool builds query and target databases with `createdb`, runs `search`, and converts the result to the BLAST-style tabular schema with `convertalis`. Runs on CPU only.

#### Applications

This tool is appropriate for genome-to-genome similarity analysis, locating homologous regions between assembled genomes, comparative genomics over closely related strains, and any nucleotide analog of the protein-search workflow.

### MMseqs2 Clustering (`mmseqs2-clustering`)

Performs `mmseqs cluster` over an inline list of sequences or a prebuilt MMseqs2 database and returns per-sequence cluster assignments. Each result records the cluster identifier and whether the sequence is the cluster representative. Runs on CPU only.

#### Applications

This tool is appropriate for deduplicating a sequence set before downstream analysis, partitioning a protein library into functional families, selecting representative sequences from a redundant collection, and any analysis that benefits from a similarity-based grouping of sequences.

### MMseqs2 Homology Search (`mmseqs2-homology-search`)

Generates a multiple sequence alignment per query protein using the ColabFold homology-search pipeline. Returns one `MSA` object per query, suitable as the MSA input to AlphaFold-class structure predictors. By default (`search_mode="remote"`) it queries the hosted ColabFold MSA API over the network and needs no local database. Set `search_mode="local"` to run MMseqs2 against a registry-provisioned reference database on disk (GPU-accelerated by default on supported hardware).

#### Applications

This tool is the proto-tools entry point for generating the MSA input to structure-prediction tools. It also drives coevolutionary analyses that identify covarying residue pairs as candidate spatial contacts, conservation analyses that highlight functionally important residues, and homolog mining for protein engineering and design pipelines.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
