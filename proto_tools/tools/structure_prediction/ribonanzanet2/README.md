<a href="https://bio-pro.mintlify.app/tools/structure-prediction/ribonanzanet2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# RibonanzaNet2

> [!NOTE]
> **License:** RibonanzaNet2 has an MIT license and may require explicit attribution when utilized. Model weights are not publicly distributed and must be requested from the provider. Please refer to [the license](https://www.kaggle.com/models/shujun717/ribonanzanet2) for full terms.
>
> The provider is Kaggle, which needs a signed-in account to download the model, so proto-tools does not download it: stage the files once as described in [SETUP.md](SETUP.md).

## Overview

[RibonanzaNet2](https://www.kaggle.com/models/shujun717/ribonanzanet2), built by Shujun He with the Das Lab at Stanford, is the second-generation RibonanzaNet foundation model. It predicts the 2A3 (SHAPE) and DMS chemical reactivity of every nucleotide of an RNA from its sequence, and a fine-tuned pairing head turns its pairwise representation into base-pair probabilities and a secondary structure that may include pseudoknots.

## Background

Chemical mapping reads RNA structure in solution: unpaired or flexible nucleotides react with the probe and paired or protected ones do not. RibonanzaNet ([He et al., 2024](https://doi.org/10.1101/2024.02.24.581671)) was trained on about two million Ribonanza 2A3 and DMS profiles. RibonanzaNet2 keeps the same sequence-plus-pairwise transformer design and scales it to 48 layers (384-dimensional sequence and 128-dimensional pair tracks, about 100 M parameters). The alpha release is the version wrapped here.

The secondary-structure tool follows the authors' public notebook `rnet2-alpha-2d-structure-inference`: five fine-tuned pairing heads each predict a symmetric pair-probability matrix, the one with the highest mean probability over entries above 0.5 is kept, and arnie's Hungarian decoder ([DasLab/arnie](https://github.com/DasLab/arnie)) assigns at most one partner per nucleotide. Because the assignment is not limited to nested pairs, pseudoknots are returned as `[]`, `{}` or `<>` brackets. An expected F1 computed from the probabilities estimates how accurate the structure is; the notebook reports it correlates at about 0.82 with true F1 on CASP15 targets.

## Tools

### RibonanzaNet2 Chemical Reactivity (`ribonanzanet2-reactivity`)

Predicts a 2A3 and a DMS reactivity value for every nucleotide of each input RNA, returned 5' to 3' in input order, with the same output fields as `ribonanzanet-reactivity`.

#### Applications

Use this to compare a designed RNA's predicted chemical-mapping profile with a target or measured profile, to check that loops are reactive and stems protected, or as a learned structure readout that is independent of free-energy folding.

#### Usage Tips

- **Read DMS mainly at A and C.** DMS methylates unpaired A and C; predicted DMS values at G and U carry little structural information.
- **Only the 2A3 and DMS channels are returned.** The decoder has 10 output channels; the upstream notebook labels only channels 0 (2A3) and 1 (DMS), so the rest are not exposed.
- **Inputs are RNA over A/C/G/U.** Sequences are uppercased and T is read as U; other characters, including N, are rejected.
- **Long sequences cost quadratic memory.** The pair track grows with the square of the length.

### RibonanzaNet2 Secondary Structure (`ribonanzanet2-secondary-structure`)

Predicts a dot-bracket structure and 1-indexed base pairs for each RNA, together with the model's confidence and expected F1, and optionally the full pair-probability matrix.

#### Applications

Use this as a pseudoknot-aware structure check for designed RNAs, for example to confirm that an intended pseudoknot is predicted, or as a second opinion next to thermodynamic folding.

#### Usage Tips

- **`theta` (default 0.5) sets how confident a pair must be.** The upstream notebook chose 0.5 on validation data; raise it for fewer, surer pairs.
- **`global_ef1` estimates structure accuracy** without a reference structure; `crossed_pair_ef1` does the same for the pseudoknotted pairs and is `None` when no pairs cross.
- **Five models run per sequence.** The ensemble costs about five forward passes of the 48-layer network; pass a single fine-tuned state dict as `model_checkpoint` to use one model.
- **`return_pair_probabilities=True` returns an L x L matrix**, which is large for long RNAs.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every RibonanzaNet2 tool in this toolkit (`ribonanzanet2-reactivity`, `ribonanzanet2-secondary-structure`).

- **Gated, user-staged weights.** The model is MIT-licensed but downloadable only from Kaggle with a signed-in account, so stage it in the managed cache or point `PROTO_RIBONANZANET2_WEIGHTS_DIR` at it ([SETUP.md](SETUP.md)). An unstaged host skips cleanly; a staged copy that differs from the tested version only prints a warning.
- **Runs on GPU by default and also on CPU.** Set `device="cpu"` for small batches without a GPU; the 48-layer model is much slower there.
- **Deterministic.** Each sequence gets one forward pass per model with no sampling, so repeated calls return the same result.
