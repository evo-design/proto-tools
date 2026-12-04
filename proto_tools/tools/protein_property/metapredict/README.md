<a href="https://bio-pro.mintlify.app/tools/protein-property/metapredict"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# metapredict

> [!NOTE]
> **License:** metapredict is open source and free for academic and commercial use under an MIT license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/idptools/metapredict/blob/master/LICENSE) for full terms.

## Overview

[metapredict](https://github.com/idptools/metapredict), from the Holehouse lab at Washington University School of Medicine, predicts per-residue intrinsic disorder from protein sequence alone. It is a small bidirectional recurrent network, so it scores whole proteomes in minutes on a CPU. This wrapper returns the per-residue scores together with the intrinsically disordered regions (IDRs) and folded domains metapredict calls from them.

## Background

[Intrinsically disordered regions](https://en.wikipedia.org/wiki/Intrinsically_disordered_proteins) lack a stable tertiary structure, yet they carry many signalling, binding and phase-separation functions. The original metapredict network was trained to reproduce a consensus of several disorder predictors from the MobiDB database ([Emenecker et al., 2021](https://doi.org/10.1016/j.bpj.2021.08.039)). V2 was trained on a hybrid of that consensus score and a predicted AlphaFold2 pLDDT ([Emenecker et al., 2022](https://doi.org/10.1101/2022.06.06.494887)). The current default, V3, keeps V2's training data but learns from real AlphaFold2 pLDDT values smoothed over a 25-residue window, in place of predicted pLDDT; its accuracy across the tree of life is benchmarked in [Lotthammer et al., 2024](https://doi.org/10.1101/2024.11.05.622168).

Scores are in [0, 1], and higher means more disordered. IDRs are called by smoothing the scores, thresholding them at a network-specific cutoff (0.5 for V3 and V2, 0.42 for V1), and then merging short gaps and dropping stretches shorter than a minimum IDR length.

## Tools

### metapredict Disorder (`metapredict-disorder`)

Predicts a disorder score for every residue of each protein, and calls its IDRs and folded domains in 1-indexed inclusive coordinates. Each result also reports the mean disorder score, the fraction of residues inside IDRs and the number of IDRs.

#### Applications

Use it to find disordered linkers and tails before structure prediction or construct design, to check that a designed region is disordered (or folded) as intended, and to compute disorder-content features across large sequence sets.

#### Usage Tips

- **`model_checkpoint` selects the network.** V3 is the upstream default and the most accurate. V1 reproduces the original "legacy" metapredict scores, and its cutoff is 0.42 rather than 0.5.
- **`disorder_threshold` only changes the IDR calls, not the scores.** Leave it unset to use the cutoff the selected network was calibrated for. The cutoff applied is reported in the output.
- **`minimum_idr_size` is a hard floor.** No IDR shorter than this (default 12 residues) is ever called, so lower it to detect short disordered loops. `gap_closure` and `minimum_folded_domain` mostly matter when it is very small.
- **Only the 20 canonical amino acids are accepted.** metapredict cannot encode `X`, `B`, `Z`, `U` or `O`, so replace or remove them first. Lowercase input is uppercased.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Runs on CPU.** V1 and V2 are tiny networks, and V3 is still fast on a CPU, so the wrapper does not use a GPU. The V1, V2 and V3 weights ship inside the pinned `metapredict==3.1.1` wheel, so the environment downloads nothing else.
- **Batched.** One call scores many sequences, and results keep the input order. Scores are rounded to 4 decimals, as upstream does. Batched and one-at-a-time predictions can differ by about 1e-7 before that rounding.
