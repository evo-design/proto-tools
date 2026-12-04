<a href="https://bio-pro.mintlify.app/tools/gene-annotation/transtermhp"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# TransTermHP

> [!NOTE]
> **License:** TransTermHP has a GPL-2.0 license. Please refer to [the license](https://transterm.cbcb.umd.edu/) for full terms.

## Overview

[TransTermHP](https://transterm.cbcb.umd.edu/) from the Salzberg and Kingsford groups at the University of Maryland finds rho-independent (intrinsic) transcription terminators in bacterial DNA. It searches both strands for a stem-loop hairpin next to a U-rich tail and gives each candidate a 0 to 100 confidence relative to random sequence of the same base composition.

## Background

An [intrinsic terminator](https://en.wikipedia.org/wiki/Intrinsic_termination) ends transcription without protein factors: a GC-rich RNA hairpin forms behind RNA polymerase and pauses it, and the weak rU:dA pairs of the following U-tract let the transcript dissociate. TransTermHP ([Kingsford et al., 2007](https://doi.org/10.1186/gb-2007-8-2-r22)) uses dynamic programming to find, at every position, the best-scoring hairpin (stem pairs, loop, gaps) adjacent to a U-rich window, and scores the 3' tail for U content. A candidate's confidence combines its hairpin and tail scores with how often such scores appear in random sequence of the same AT content (the `expterm.dat` background distributed with the program).

### Learning Resources

- [TransTermHP home page](https://transterm.cbcb.umd.edu/) (University of Maryland) - downloads, precomputed genome predictions and the USAGE notes, including the recipe for running without a genome annotation.

## Tools

### TransTermHP Terminator Prediction (`transtermhp`)

Scans DNA sequences on both strands and returns, per sequence, every terminator whose confidence reaches `min_confidence`, with 1-indexed coordinates, strand, confidence, hairpin and tail scores, and the hairpin split into flanks, stems and loop.

#### Applications

Use this to check that a designed terminator is recognised as one, to rank terminator variants by confidence, or to flag unintended terminators inside a designed operon or coding sequence before synthesis.

#### Usage Tips

- **Sequences must be at least 75 nt.** TransTermHP refuses sequences no longer than its maximum hairpin length plus 15 (74 nt). Score a short designed terminator with its real flanking context, or with neutral padding.
- **`min_confidence` defaults to 76, the TransTermHP default.** Lower it (to 0 to see every candidate) when comparing weak variants, since a design whose confidence falls below the threshold returns no call at all.
- **Sequence fields are written on the input strand.** For a `-` strand terminator the U-tract sits in `left_flank` as A's; reverse-complement the fields to read the RNA.
- **Confidence is not a measured strength.** It reflects how unusual the hairpin and tail are compared with random sequence. It correlates with termination efficiency but is not calibrated to fold reduction in expression.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every TransTermHP tool in this toolkit (`transtermhp`).

- **Runs on CPU only.** TransTermHP is a compiled C++ program installed from bioconda. One call runs it once over all sequences.
- **Runs without a genome annotation.** Each sequence is framed by two 2 nt pseudo-genes in tail-to-tail orientation, following the TransTermHP USAGE notes, so terminators on both strands are in a scored context. Upstream notes this mode is less tested than genome-wide runs.
- **Scoring parameters are fixed.** The hairpin and tail scoring constants are those the bundled `expterm.dat` was calibrated with. Changing them would require recalibrating the background, so they are not exposed.
