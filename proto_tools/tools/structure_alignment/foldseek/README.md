<a href="https://proto.evodesign.org/docs/tools/structure-alignment/foldseek"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Foldseek

![Foldseek](https://proto-bio.github.io/proto-assets/images/tool/foldseek/hero.png)

> [!NOTE]
> **License:** Foldseek has a GPL-3.0 license. Please refer to [the license](https://github.com/steineggerlab/foldseek/blob/master/LICENSE.md) for full terms.

## Overview

[Foldseek](https://github.com/steineggerlab/foldseek) is a structural search and alignment tool from the [Steinegger Lab](https://steineggerlab.com/) at Seoul National University. It encodes each residue of a protein structure as a discrete letter over a learned structural alphabet, then performs sensitive alignment over those letter sequences alongside the underlying amino acids. The result is structural homology search at sequence-search speed, together with complementary clustering, multimer-search, and reciprocal-best-hits operations.

## Background

Foldseek ([van Kempen et al., 2024](https://doi.org/10.1038/s41587-023-01773-0)) performs structural homology search, identifying distant evolutionary relatives of a query protein by structural similarity rather than sequence similarity. Each residue of a protein structure is represented as a discrete letter over a learned structural alphabet (the 3Di alphabet) that captures the tertiary interactions between that residue and its spatial neighbours. Pairs of structures are then aligned by running MMseqs2-style sensitive sequence alignment over the 3Di strings together with the underlying amino-acid sequences. The original publication reports that this approach decreases computation times by four to five orders of magnitude relative to the established structural aligners Dali, TM-align, and CE. Foldseek can also accept amino-acid sequences directly, in which case the bundled [ProstT5](https://github.com/mheinzinger/ProstT5) language model predicts a 3Di sequence before alignment.

Foldseek-Multimer ([Kim et al., 2025](https://doi.org/10.1038/s41592-025-02593-7)) extends the same machinery to multi-chain complexes. It computes pairwise chain-to-chain alignments and then clusters their superposition vectors to identify mutually compatible chain pairs. The multimer publication reports speedups of three to four orders of magnitude over the gold-standard multimer aligner while producing comparable alignments, and demonstrates that the method aligns billions of complex pairs within 11 hours of compute. The Foldseek codebase is released as open source by the [Steinegger Lab](https://steineggerlab.com/) at [steineggerlab/foldseek](https://github.com/steineggerlab/foldseek), and the same group operates a public web service at [search.foldseek.com](https://search.foldseek.com) that the remote execution modes of this toolkit target.

### Learning Resources

- [steineggerlab/foldseek](https://github.com/steineggerlab/foldseek) (Steinegger Lab, Seoul National University). Official repository and command-line interface for `easy-search`, `easy-cluster`, `easy-multimersearch`, `easy-multimercluster`, and `easy-rbh`.
- [search.foldseek.com](https://search.foldseek.com) (Steinegger Lab). The public web service that the remote execution mode targets.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### Foldseek Search (`foldseek-search`)

Aligns a single-chain query structure against one or more reference databases and returns a ranked list of structural hits. The remote execution mode submits the query to the Steinegger Lab web service and downloads the result archive. The local execution mode runs `foldseek easy-search` against a user-supplied target database.

#### Applications

This tool is the structural analogue of BLAST. It is the appropriate first step for detecting distant homologues that fall below the sequence-similarity twilight zone (commonly cited as below 30 percent pairwise identity), for finding structural templates against the [AlphaFold Database](https://alphafold.ebi.ac.uk/) when no experimental structures are available for a target, and for assessing whether a designed protein recapitulates a known fold or represents a novel topology.

### Foldseek Cluster (`foldseek-cluster`)

Groups a set of structures into clusters by 3Di structural similarity using `foldseek easy-cluster`. Inputs can be structure text (PDB or mmCIF) or amino-acid sequences (FASTA). The latter are routed through the bundled ProstT5 language model, which predicts a 3Di sequence per input before clustering proceeds.

#### Applications

This tool is appropriate for deduplicating a set of designed structures before downstream analysis, for surveying fold families across a screened library, and for partitioning a large structure collection into representative groups for further inspection. Clusters with a single member identify structurally isolated entries that share no near-neighbour in the input set.

### Foldseek Multimer Search (`foldseek-multimer-search`)

Aligns a multi-chain query complex against multimer-aware reference databases using the same execution-mode pattern as `foldseek-search`. The remote service hosts the multimer endpoint, and the local execution mode runs `foldseek easy-multimersearch` against a user-supplied target database.

#### Applications

This tool ranks reference complexes by structural similarity to a query complex. It is appropriate for finding natural complexes that resemble a designed binder-target pose, for identifying multi-chain assemblies that share interface architecture with a query, and for mining experimentally determined complexes that match a hypothesised binding mode. Sequence-only methods cannot perform the equivalent search because chain compatibility is governed by tertiary contacts rather than sequence similarity.

### Foldseek Multimer Cluster (`foldseek-multimercluster`)

Groups a set of multi-chain assemblies into clusters using `foldseek easy-multimercluster`, which combines per-chain TM-score and interface lDDT into a multimer-level similarity score. Inputs are multi-chain PDB or mmCIF text.

#### Applications

This tool is appropriate for partitioning a candidate set of designed complexes by overall complex geometry, for selecting structurally diverse representatives from a larger pool of binder-target poses, and for analysing the structural diversity of an experimentally determined complex collection.

### Foldseek Reciprocal Best Hits (`foldseek-rbh`)

Performs a reciprocal-best-hits structural search between a single-chain query and a target database using `foldseek easy-rbh`. Only mutual best matches are returned, in contrast to the all-hit output of `foldseek-search`.

#### Applications

This tool produces conservative one-to-one structural correspondences. It is appropriate for structural orthology calls between species, for mapping designed proteins to their closest natural counterpart in a curated reference set, and for any analysis in which the absence of a reciprocal best match should be interpreted as no confident correspondence.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
