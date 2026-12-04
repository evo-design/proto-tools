<a href="https://bio-pro.mintlify.app/tools/sequence-alignment/cas-offinder"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Cas-OFFinder

> [!NOTE]
> **License:** Cas-OFFinder is open source and free for academic and commercial use under a BSD-3-Clause license. Please refer to [the license](https://github.com/snugel/cas-offinder/blob/master/LICENSE) for full terms.

## Overview

[Cas-OFFinder](https://github.com/snugel/cas-offinder), from Sangsu Bae, Jeongbin Park and Jin-Soo Kim, enumerates every site in a genome where a CRISPR guide RNA could direct its nuclease: each position where the PAM matches and the protospacer differs from the guide by no more than a set number of mismatches. It is the standard exhaustive off-target enumerator behind many guide-design pipelines, and it works for any PAM (SpCas9, SaCas9, Cas12a and others) given as an IUPAC motif.

## Background

A Cas9 or Cas12a nuclease cleaves where its guide RNA base-pairs with a protospacer next to a PAM. Mismatched sites can still be cut, so the number and mismatch profile of near-matching genomic sites is a key measure of guide specificity. Cas-OFFinder ([Bae et al., 2014](https://doi.org/10.1093/bioinformatics/btu048)) searches the whole genome with no seed or mismatch-position limits, unlike seed-and-extend aligners such as Bowtie, by first finding every PAM-compatible position and then counting protospacer mismatches in parallel with OpenCL. Its output is an exhaustive candidate list; ranking candidates by cleavage likelihood (for example with the CFD score) is a separate step.

### Learning Resources

- [snugel/cas-offinder](https://github.com/snugel/cas-offinder) (Jeongbin Park) - source, build instructions and the job-file format the wrapper writes.

## Tools

### Cas-OFFinder Off-Target Search (`cas-offinder-search`)

Searches a local reference FASTA for every site matching each guide plus the PAM within `max_mismatches`. Returns, per guide, the sites with chromosome, 1-indexed coordinates, strand, the site sequence (mismatched bases in lowercase) and the mismatch count, fewest mismatches first.

#### Applications

Use this to check a CRISPR guide's specificity before choosing it for a knockout or a screen: a good guide has one perfect site and few sites at one or two mismatches. It also confirms that a designed guide has an on-target site at all in the intended genome, and supplies the candidate list that off-target scoring models rank. Pair it with [`rs3`](https://bio-pro.mintlify.app/tools/sequence-scoring/rs3) for on-target activity, or use [`crispritz-search`](https://bio-pro.mintlify.app/tools/sequence-alignment/crispritz) when DNA or RNA bulges must be counted too.

#### Usage Tips

- **Set the PAM for the nuclease.** The default `NGG` is SpCas9; `NRG` also catches the weaker NAG sites, `NNGRRT` is SaCas9, and Cas12a uses `TTTV` with `pam_side="five_prime"`. The PAM must match exactly; mismatches are counted in the protospacer only.
- **Search time grows quickly with `max_mismatches`.** Three to four mismatches is the usual range for a human genome; the number of reported sites grows roughly tenfold per extra mismatch.
- **Bulges are not searched.** This wrapper runs Cas-OFFinder 2.4.1, which counts substitutions only.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Cas-OFFinder tool in this toolkit (`cas-offinder-search`).

- **Runs on the CPU through OpenCL.** setup installs Cas-OFFinder 2.4.1 from bioconda with the pocl CPU runtime and binutils, which pocl uses to link its kernels. `num_threads=0` (the default) uses every CPU the process may run on.
- **Local reference only.** `reference_fasta` is an uncompressed FASTA file or a directory of FASTA files on local disk, so the tool runs only with `device="cpu"`.
- **Coordinates are 1-indexed and inclusive on the plus strand.** `start` is the leftmost base of the site whatever the strand; `site_sequence` reads 5' to 3' on the matched strand, protospacer and PAM together.
- **Chromosome names are the first word of each FASTA header.**
