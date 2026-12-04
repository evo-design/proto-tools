<a href="https://bio-pro.mintlify.app/tools/gene-annotation/infernal"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Infernal

> [!NOTE]
> **License:** Infernal is open source and free for academic and commercial use under a BSD-3-Clause license. Please refer to [the license](https://github.com/EddyRivasLab/infernal/blob/master/LICENSE) for full terms.

## Overview

[Infernal](http://eddylab.org/infernal/) (INFERence of RNA ALignment), from the Eddy/Rivas laboratory and the NCBI, searches nucleotide sequences for structured RNAs using covariance models (CMs), profiles that score both sequence and base-paired secondary structure. This toolkit wraps its `cmscan` and `cmsearch` programs and ships the [Rfam 15.1](https://rfam.org/) family library as the default model database, so a call returns which RNA families each sequence contains, where, and with what significance.

## Background

A [covariance model](https://en.wikipedia.org/wiki/Stochastic_context-free_grammar) is a profile stochastic context-free grammar built from a structure-annotated multiple alignment. Because it scores compensatory base-pair changes as well as primary sequence, it detects remote homologs of tRNAs, rRNAs, riboswitches, ribozymes and other structured RNAs that sequence-only profiles miss. Infernal 1.1 ([Nawrocki & Eddy, 2013](https://doi.org/10.1093/bioinformatics/btt509)) made CM search practical by putting an HMM filter pipeline in front of the expensive CM stages, a roughly 100-fold speedup over Infernal 1.0, and by detecting truncated hits at sequence ends.

[Rfam](https://rfam.org/) ([Ontiveros-Palacios et al., 2025](https://doi.org/10.1093/nar/gkae1023)) is the curated database of RNA families built with Infernal. Every Rfam family carries a CM with curated gathering (GA), trusted (TC) and noise (NC) bit-score thresholds; a hit above GA is what Rfam itself counts as a family member. Release 15.1 has 4,227 families.

### Learning Resources

- [Infernal User's Guide](http://eddylab.org/infernal/) (Eddy/Rivas Laboratory) - the reference for the command-line options, filter pipeline, truncated-hit handling and the tabular output columns this wrapper parses.
- [Rfam documentation](https://docs.rfam.org/) (EMBL-EBI) - how Rfam families, clans and gathering thresholds are built, and the recommended `cmscan` settings for genome annotation.

## Tools

### Infernal cmscan (`infernal-cmscan`)

Scans each input sequence against every model in a pressed CM database (Rfam 15.1 by default) and returns, per sequence, its hits sorted by E-value, with model and sequence coordinates, strand, truncation status, bit score, E-value and inclusion flag.

#### Applications

Use this to annotate the RNA families in a sequence: to check that a designed sequence is recognized as the intended family (for example a tRNA, a riboswitch or a self-cleaving ribozyme), to annotate the non-coding RNAs in a contig, or to screen generated sequences for unintended structured RNAs. Each sequence's E-values depend only on that sequence, so results do not change with batch composition and are cached per sequence.

#### Usage Tips

- **Set `bit_cutoffs="gathering"` to call Rfam family membership.** The default reporting threshold (`evalue_threshold=10`) lists weak hits too; the Rfam GA cutoffs are the curated per-family thresholds. Rfam's own annotation pipeline adds `pipeline="rfam"` and `nohmmonly=True`.
- **Hits from related families overlap.** Rfam groups related families into clans (for example the several tRNA-like families), so one locus can hit more than one model. Use the `top_hit` of a sequence, or compare scores, rather than counting hits.
- **Custom CM files are pressed on the fly.** A `cm_database` path without `cmpress` index files is pressed into a temporary directory for each call; press large databases once with `cmpress` beforehand.

### Infernal cmsearch (`infernal-cmsearch`)

Searches all input sequences together, as one target database, with each model in a CM file. Returns the same per-sequence hit records as `infernal-cmscan`.

#### Applications

Use this to find every instance of one RNA family across many sequences, for example all tRNA genes in a set of contigs with a single-family CM, or to score a library of designs against a family model. Point `cm_database` at a CM file holding the families of interest.

#### Usage Tips

- **E-values depend on the whole batch.** cmsearch computes E-values against the total length of all sequences in the call, so the same sequence scores a different E-value in a different batch. Set `z_value` (search space in Mb) to make E-values comparable across calls; the call is not split per sequence for this reason.
- **Prefer a small CM file.** Running cmsearch with all of Rfam (the default) does the same work as `infernal-cmscan`; cmsearch pays off when the CM file holds one or a few families and the sequence set is large.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Infernal tool in this toolkit (`infernal-cmscan`, `infernal-cmsearch`).

- **Runs on CPU only.** Infernal 1.1.5 is installed from bioconda. `num_threads=0` (the default) uses every CPU the process may run on, which under a scheduler is the allocation, not the whole machine.
- **Rfam is provisioned once.** The first setup downloads Rfam 15.1 `Rfam.cm.gz` (~46 MB, SHA-256 checked) into the infernal weights folder and presses it (~690 MB on disk). Set `PROTO_INFERNAL_WEIGHTS_DIR` to keep it elsewhere.
- **Coordinates are 1-indexed and inclusive, as Infernal reports them.** On the minus strand `seq_from` is greater than `seq_to`.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order.** DNA and RNA are both accepted; IUPAC ambiguity codes pass through to Infernal.
