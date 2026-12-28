<a href="https://proto.evodesign.org/docs/tools/orf-prediction/prodigal"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Prodigal

![Prodigal](https://proto-bio.github.io/proto-assets/images/tool/prodigal/hero.png)

> [!NOTE]
> **License:** Prodigal has a GPL-3.0 license. Please refer to [the license](https://github.com/hyattpd/Prodigal/blob/GoogleImport/LICENSE) for full terms.

## Overview

[Prodigal](https://github.com/hyattpd/Prodigal) is a [gene-prediction](https://en.wikipedia.org/wiki/Gene_prediction) program for [bacterial](https://en.wikipedia.org/wiki/Bacteria) and [archaeal](https://en.wikipedia.org/wiki/Archaea) genomes developed by Hyatt and colleagues at Oak Ridge National Laboratory. It predicts protein-coding genes using a [dynamic-programming](https://en.wikipedia.org/wiki/Dynamic_programming) algorithm that scores candidates by their coding potential, ribosome binding site strength, and [start codon](https://en.wikipedia.org/wiki/Start_codon) usage. This toolkit invokes Prodigal through the [pyrodigal](https://github.com/althonos/pyrodigal) Python interface and exposes a single registered tool that returns the predicted genes per input sequence together with their nucleotide and amino-acid sequences and Prodigal-specific annotations.

## Background

Prodigal ([Hyatt, Chen, LoCascio, Land, Larimer, and Hauser, 2010](https://doi.org/10.1186/1471-2105-11-119)) was developed as a fast and accurate replacement for earlier prokaryotic gene-prediction programs. The published method targets three specific objectives, namely improved gene-structure prediction, improved translation initiation site recognition, and reduction in the false-positive rate. The authors report that Prodigal achieves favourable results against the gene finders that were the established standard at the time of publication, and the program has since become one of the most widely used tools for automated prokaryotic genome annotation.

Prokaryotic gene prediction is straightforward relative to eukaryotic gene prediction because prokaryotic genes are contiguous, are not interrupted by [introns](https://en.wikipedia.org/wiki/Intron), and often begin with a [Shine-Dalgarno ribosome binding site](https://en.wikipedia.org/wiki/Shine-Dalgarno_sequence) located a short distance upstream of the start codon, typically around 5 to 10 nucleotides. Prodigal exploits these regularities by combining a dynamic-programming search across candidate [open reading frames](https://en.wikipedia.org/wiki/Open_reading_frame) with scoring terms for coding-region hexamer frequencies, the presence and strength of a recognised ribosome binding site motif, and the identity of the start codon. The program supports two operating modes. In single-genome mode it first trains its scoring parameters on the input sequence itself and then predicts genes using those trained parameters, which requires at least approximately 100 kilobases of input sequence for reliable training. In meta mode it applies a set of pre-trained parameters from a curated panel of reference genomes, which is appropriate for short contigs, draft assemblies, and [metagenomic](https://en.wikipedia.org/wiki/Metagenomics) samples.

This toolkit uses [pyrodigal](https://github.com/althonos/pyrodigal) ([Larralde, 2022](https://doi.org/10.21105/joss.04296)), a Python interface to Prodigal that exposes the original C implementation through Python bindings with SIMD-accelerated coding-region scoring. The interface reproduces the predictions of the reference Prodigal program while removing the need to manage an external command-line invocation.

### Learning Resources

- [hyattpd/Prodigal](https://github.com/hyattpd/Prodigal) (Hyatt, Oak Ridge National Laboratory). Official Prodigal source code and command-line reference.
- [althonos/pyrodigal](https://github.com/althonos/pyrodigal) (Larralde, EMBL). Python interface to Prodigal used by this toolkit, with extended documentation and API reference at [pyrodigal.readthedocs.io](https://pyrodigal.readthedocs.io/).

## Tools

### Prodigal ORF Prediction (`prodigal-prediction`)

Predicts protein-coding genes in one or more prokaryotic DNA sequences using Prodigal through the pyrodigal interface. Each returned gene carries its nucleotide and translated amino-acid sequence, 1-indexed start and end coordinates on the parent sequence, strand, reading frame, partial-gene status, [GC content](https://en.wikipedia.org/wiki/GC-content), start codon identity, and the detected ribosome binding site motif and spacer.

#### Applications

This tool is appropriate for the gene-calling step of any analysis that begins with raw prokaryotic DNA sequences and needs a curated set of protein-coding genes rather than an exhaustive enumeration of all open reading frames. Representative applications include initial gene annotation of a newly assembled bacterial or archaeal genome, recovery of protein-coding genes from metagenomic contigs for downstream functional or taxonomic analysis, and generation of translated protein sequences for subsequent homology search or domain annotation.

#### Usage Tips

- **`meta_mode` selects the operating mode and is the most consequential setting.** The default of `meta_mode=True` applies a panel of pre-trained parameters that is appropriate for short contigs, draft assemblies, and metagenomic samples. A value of `meta_mode=False` instead trains scoring parameters on the input sequence itself and requires at least approximately 100 kilobases of input for reliable training. The single-genome mode is appropriate for complete or near-complete genomes when sufficient training sequence is available.
- **`translation_table` selects the [genetic code](https://en.wikipedia.org/wiki/Genetic_code) and is only consulted in single-genome mode.** In meta mode the pre-trained metagenomic models carry their own internal translation tables, and this parameter has no effect on the output. The default value of `"bacterial"` corresponds to NCBI table 11 (bacterial, archaeal, and plant plastid code). A value of `"mycoplasma"` selects NCBI table 4 (Mycoplasma and Spiroplasma), and `"standard"` selects NCBI table 1 (the standard genetic code). Additional supported NCBI tables are appropriate for organisms that use the corresponding alternative codes.
- **`closed_ends` controls whether partial genes at sequence boundaries are reported.** The default of `closed_ends=False` allows partial genes at the 5' and 3' ends of each input sequence, which is appropriate for linear contigs and draft assemblies in which real genes may extend across the assembly boundary. A value of `closed_ends=True` prevents partial-gene predictions and is appropriate for complete circular genomes such as bacterial chromosomes and plasmids, in which there are no true sequence ends.
- **`min_gene` is the minimum gene length in nucleotides and defaults to 90.** This corresponds to approximately 30 amino acids. Lower values can be considered for draft assemblies in which short gene fragments are expected at contig boundaries, while higher values are appropriate when only larger, well-defined genes are of interest.
- **`mask=True` excludes regions of unresolved nucleotides from gene calling.** When the input contains runs of `N` characters representing low-quality or gap regions, a value of `mask=True` prevents Prodigal from calling genes that span those regions, which is appropriate for draft assemblies with significant unresolved sequence content.
- **Partial-gene status is reported as a two-digit code on each predicted gene.** A status of `00_00` indicates a complete gene with both a start and a stop codon present in the input. A status of `10_00` indicates a gene that is truncated at the 5' end of the input, `00_01` indicates truncation at the 3' end, and `10_01` indicates truncation at both ends. Partial genes commonly represent real coding sequences that extend beyond the boundary of the input and should not be excluded from downstream analyses without consideration.

## Toolkit Notes

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Prodigal tool in this toolkit (`prodigal-prediction`).

- **Prodigal is appropriate for prokaryotic genomes only.** The scoring model is calibrated for bacterial and archaeal gene structure, and the program does not handle introns. Eukaryotic gene prediction requires a dedicated eukaryotic gene finder.
- **Input sequences are accepted as a single string or a list of strings and are normalised to uppercase before gene calling.** IUPAC ambiguity codes are permitted in the input. The validator raises an error when the input contains characters that are not recognised DNA nucleotides or IUPAC codes.
- **`num_threads` controls the parallelism used to process multiple input sequences.** Each input sequence is processed by an independent worker, so increasing the thread count benefits batches of many sequences but has no effect on a single input. The default automatically detects the number of available CPU cores.
- **Position fields are 1-indexed to match standard biological residue numbering conventions.** Gene start and end positions on the parent sequence follow the conventions used in GenBank annotations and the published literature, so positions can be compared directly against external references without conversion.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
