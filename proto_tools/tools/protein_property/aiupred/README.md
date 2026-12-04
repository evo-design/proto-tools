<a href="https://bio-pro.mintlify.app/tools/protein-property/aiupred"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# AIUPred

> [!NOTE]
> **License:** AIUPred is licensed under Custom (ELTE AIUPred Academic License) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/doszilab/AIUPred/blob/cfc02822076197a0c9cd80ee2f1905007e8b0b3b/LICENSE.md) for full terms.

## Overview

[AIUPred](https://github.com/doszilab/AIUPred) is a protein disorder predictor from Gábor Erdős and Zsuzsanna Dosztányi at Eötvös Loránd University. It is the successor of IUPred. From a single sequence, it assigns every residue a disorder score. It can also add a propensity for disordered binding regions and for flexible linkers. It needs no alignment or structure, so it is fast enough for proteome-scale screens and for scoring designed sequences.

## Background

[Intrinsically disordered proteins and regions](https://en.wikipedia.org/wiki/Intrinsically_disordered_proteins) (IDPs/IDRs) carry out their functions without a single stable fold. IUPred estimated disorder from pairwise residue interaction energies: a segment that cannot form enough favorable contacts to fold is predicted to be disordered. AIUPred keeps that energy-estimation framework but learns it with a transformer. The network embeds each residue in a 101-residue window into an "energy embedding", and a decoder maps the embedding to a disorder probability that is calibrated so 0.5 is the optimal cutoff ([Erdős and Dosztányi, 2024](https://doi.org/10.1093/nar/gkae385)).

AIUPred-binding reuses the same embedding with a decoder trained by transfer learning to find disordered regions that bind a partner and become ordered on binding ([Erdős et al., 2025](https://doi.org/10.1016/j.jmb.2025.169071)). The linker score combines the disorder and binding profiles: disordered residues that are not binding sites score high, and terminal disordered tails are down-weighted. Redox mode predicts disorder twice, once for the native sequence and once with every cysteine changed to serine. Regions that become disordered only without their cysteines are reported as redox-sensitive.

## Tools

### AIUPred Disorder Prediction (`aiupred-predict`)

Returns a per-residue disorder profile for each protein. Binding, linker, and redox profiles are added when requested. Each result also reports the mean disorder and the fraction of disordered residues.

#### Applications

Use it to annotate intrinsically disordered regions in natural or designed proteins, to check that a designed IDR is predicted to be disordered, or to locate putative disordered binding motifs. It is cheap enough to run on every candidate in a design loop.

#### Usage Tips

- **Threshold `disorder` at 0.5.** Upstream calibrates the score so that 0.5 is the optimal binarization cutoff. `disordered_fraction` counts residues at or above it.
- **`predict_binding` and `predict_linker` are off by default,** as in the upstream CLI (`-b`, `-l`). Binding profiles are smoothed with a Savitzky-Golay filter only for sequences of 11 or more residues, as upstream does.
- **Redox mode changes the linker input.** With `redox=True`, `disorder` stays the native-sequence profile, and `redox_plus_disorder` holds the Cys-to-Ser profile. Upstream computes the linker profile from the Cys-to-Ser profile in this mode, and so does this wrapper.
- **Only the 20 canonical amino acids and `X` are accepted.** Upstream silently scores any other character as `X`, but this wrapper rejects them. Write unknown residues as `X`.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every AIUPred tool in this toolkit (`aiupred-predict`).

- **GPU by default, CPU works.** The networks are small, about 170 MB of weights. CPU runs give the same scores up to float noise but are slower. Sequences longer than 1,000 residues are scored in overlapping 1,000-residue chunks, as upstream does.
- **Weights ship with the package.** `setup.sh` installs AIUPred from GitHub at a pinned commit, and the weights come with it, so there is no separate download. Installing it is subject to the academic license above.
- **Academic use only, local only.** The package is free for academic users only, with no commercial use or redistribution, and its terms take effect on download; commercial users must contact the ELTE Innovation Center. The license forbids offering the program to other users or through a fee-paying service, so the tool never runs on a hosted worker.
