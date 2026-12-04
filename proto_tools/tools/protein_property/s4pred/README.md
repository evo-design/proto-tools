<a href="https://bio-pro.mintlify.app/tools/protein-property/s4pred"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# S4PRED

> [!NOTE]
> **License:** S4PRED has a GPL-3.0 license. Please refer to [the license](https://github.com/psipred/s4pred/blob/main/LICENSE) for full terms.

## Overview

[S4PRED](https://github.com/psipred/s4pred), from David Jones' group at University College London (the PSIPRED group), predicts 3-state protein secondary structure (coil, helix, strand) from a single amino acid sequence, with no multiple sequence alignment or homology search. This toolkit returns, for each sequence, the per-residue state string, the per-residue state probabilities, and the helix, strand and coil fractions.

## Background

Classical [secondary-structure](https://en.wikipedia.org/wiki/Protein_secondary_structure) predictors such as PSIPRED reach their best accuracy from a profile built by searching a sequence database, which is slow and unavailable for orphan, designed or de novo sequences. [Moffat and Jones (2021)](https://doi.org/10.1093/bioinformatics/btab491) trained S4PRED with a semi-supervised scheme: PSIPRED-derived pseudo-labels on about 1.08 million UniRef50 sequences, combined with labelled PDB chains, teach a single-sequence model. The paper reports a Q3 of about 75% on the CB513 benchmark, which was state of the art for single-sequence methods at publication.

The model is an ensemble of five three-layer bidirectional GRU networks over a learned residue embedding. The ensemble averages the five members' per-residue log-probabilities. S4PRED predicts the three-state reduction of DSSP: `H` (helix), `E` (strand) and `C` (everything else).

## Tools

### S4PRED Secondary Structure (`s4pred-secondary-structure`)

Predicts coil, helix or strand for every residue of each input sequence and returns the state string, the per-residue C/H/E probabilities and composition metrics.

#### Applications

Use it to check that a designed or generated sequence has the intended secondary-structure content (for example, an all-helical bundle or a beta-rich domain) without folding it, or to compare a sequence-level prediction against DSSP on a predicted structure (`dssp-secondary-structure`). It is fast enough to screen large sequence sets.

#### Usage Tips

- **Probability columns are ordered C, H, E.** This matches the state string alphabet and S4PRED's own `.ss2` output. `mean_confidence` is the mean probability of the predicted state.
- **Use uppercase one-letter codes.** `X`, `B`, `Z`, `U` and `O` are accepted and read as S4PRED's single unknown-residue token. Lowercase letters, gaps and other characters are rejected rather than silently read as unknown, which is what the upstream script would do.
- **Sequences are predicted one at a time,** as in the upstream script, so a prediction never depends on the rest of the batch.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every S4PRED tool in this toolkit (`s4pred-secondary-structure`).

- **GPU optional.** The default device is `cuda`, but the ensemble (about 450 MB of weights) runs comfortably on CPU with `device="cpu"`.
- **Setup downloads code and weights.** The env build checks out the GPL-3.0 upstream repository at a pinned commit (tag v1.2.1) and downloads the five-model weight tarball (about 400 MB) from the PSIPRED group's public server, verifying its SHA-256.
- **Three states only.** For 8-state DSSP labels, predict a structure and run `dssp-secondary-structure` on it.
