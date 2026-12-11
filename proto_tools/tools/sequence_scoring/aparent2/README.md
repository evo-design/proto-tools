<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/aparent2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# APARENT2

> [!NOTE]
> **License:** APARENT2 is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/johli/aparent-resnet/blob/master/LICENSE) for full terms.

## Overview

APARENT2 is a residual convolutional network from the Seelig lab at the University of Washington ([aparent-resnet](https://github.com/johli/aparent-resnet)) that predicts where a human pre-mRNA 3' end is cleaved and polyadenylated. Given a sequence of up to 205 nt, it returns the probability of cleavage after every nucleotide, the predicted poly(A) usage of the sequence and its dominant cleavage site.

## Background

Cleavage and polyadenylation end most human mRNAs. The poly(A) signal hexamer (AAUAAA or a variant) recruits CPSF about 10 to 30 nt upstream of the cleavage site, and GU- or U-rich downstream elements recruit CstF; together they set both whether and where a transcript is cleaved. [Linder et al. (2022)](https://doi.org/10.1186/s13059-022-02799-4) trained APARENT2 on millions of randomized and designed 3'-UTR reporters in HEK293 cells (the MPRA of [Bogard et al., 2019](https://doi.org/10.1016/j.cell.2019.04.046)), with cleavage measured at nucleotide resolution. It predicts a distribution over 206 outcomes: cleavage after each of the 205 window positions, or further downstream.

## Tools

### APARENT2 Cleavage (`aparent2-cleavage`)

Places each sequence in the 205-nt model window, runs the published ResNet and reports cleavage probabilities in the sequence's own coordinates.

#### Applications

Use this to locate the cleavage site of a candidate 3' end, to compare poly(A) usage between variants of a polyadenylation signal, or as a nucleotide-resolution oracle when designing 3' ends.

#### Usage Tips

- **Positions follow the cleavage convention.** `dominant_cleavage_pos` and `cleavage_probs[i - 1]` refer to cleavage right after nucleotide `i` (1-based), so the position is the last nucleotide before the poly(A) tail, as in PolyASite. On 1,000 PolyASite 2.0 sites the most common difference between the predicted and the annotated site is 0 on both strands.
- **Short sequences are padded with the reporter.** By default a sequence starts at window position 1 (`window_start`) and the positions after it hold the reporter sequence that followed the variable region in the designed MPRA (`padding="construct"`). `padding="zeros"` instead leaves them empty, as upstream's sliding-window scanner does; on 120-nt human 3' ends this lowered the fraction of sites predicted within 5 nt from 0.60 to 0.50. Positions before `window_start` are always empty.
- **`polya_usage` counts cleavage inside the sequence.** Cleavage in the padding or beyond the window is excluded; `distal_prob` reports the part beyond the window.
- **Give full 205-nt windows when you have genomic context.** Upstream scores native sites on 205 nt of genomic sequence with the poly(A) signal at position 71 and the `array` library bias, which is the default `library`.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every APARENT2 tool in this toolkit (`aparent2-cleavage`).

- **Runs on CPU without a deep learning framework.** The worker reads the published Keras weights with h5py and evaluates the network in NumPy; thousands of sequences take seconds.
- **Trained in one context.** Predictions describe reporters in HEK293 cells; tissue- and cell-type-specific alternative polyadenylation is not modelled.
