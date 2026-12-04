<a href="https://bio-pro.mintlify.app/tools/structure-prediction/ipknot"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# IPknot

> [!NOTE]
> **License:** IPknot has a GPL-3.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/satoken/ipknot/blob/master/COPYING) for full terms.

## Overview

[IPknot](https://github.com/satoken/ipknot), developed by Kengo Sato and colleagues, predicts RNA secondary structures that include pseudoknots. It computes base-pairing probabilities with a probabilistic folding model and then decodes the structure by integer programming, which lets it place crossing base pairs on separate pseudoknot levels. It is fast enough for long RNAs and runs on CPU.

## Background

A pseudoknot forms when bases in a loop pair with bases outside that loop, so that two helices cross. Pseudoknots occur in ribozymes, riboswitches, telomerase RNA, tmRNA and ribosomal frameshift signals, but the standard nested dynamic programs used by minimum-free-energy folders such as ViennaRNA cannot represent them.

IPknot ([Sato et al., 2011](https://doi.org/10.1093/bioinformatics/btr215)) decomposes a pseudoknotted structure into a small number of nested levels. It first computes base-pairing probabilities, by default with LinearPartition using CONTRAfold parameters ([Sato and Kato, 2022](https://doi.org/10.1093/bib/bbab395)), and then solves an integer program that maximizes the expected accuracy of the predicted pairs subject to per-level probability thresholds. When several candidate thresholds are given, or `auto` is used, IPknot picks the combination with the highest pseudo-expected accuracy. Optional iterative refinement recomputes the probabilities conditioned on the previous prediction.

## Tools

### IPknot Pseudoknot Structure Prediction (`ipknot-prediction`)

Folds each input RNA and returns its structure in extended dot-bracket notation, where `()` marks first-level pairs and `[]`, `{}` mark pairs on further pseudoknot levels.

#### Applications

Use this to check whether a designed RNA forms an intended H-type pseudoknot or kissing interaction, to predict pseudoknotted structures of ribozymes, riboswitches and frameshift elements, or as a pseudoknot-capable complement to ViennaRNA when scoring RNA designs against a target structure.

#### Usage Tips

- **`thresholds` sets both the number of pseudoknot levels and their pair-probability cutoffs.** The default `["auto", "auto"]` predicts two levels and searches the candidates 0.5, 0.25, 0.125 and 0.0625 for each. Give one entry for a nested (pseudoknot-free) prediction, three for structures with three crossing levels, or `_`-joined values such as `"0.5_0.25"` to restrict the search.
- **`model` chooses how base-pairing probabilities are computed.** `LinearPartition-C` (default) and `LinearPartition-V` use linear-time beam search with CONTRAfold or ViennaRNA parameters and suit long sequences. `ViennaRNA` and `Boltzmann` (McCaskill algorithm with ViennaRNA or Boltzmann-likelihood parameters) and `CONTRAfold` compute exact, cubic-time probabilities.
- **`beam_size` (default `100`) applies only to the LinearPartition models.** Larger beams approach the exact partition function at higher cost; `0` disables pruning.
- **`refinement` (default `1`) is the number of iterative refinement rounds.** Set `0` to decode directly from the initial probabilities.
- **`allow_isolated` (default `False`) permits lonely base pairs.** The default forbids helices of length one, as IPknot does.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every IPknot tool in this toolkit (`ipknot-prediction`).

- **Runs on CPU, Linux x86_64 only.** The environment installs the upstream statically linked v1.1.0 release binary, and upstream publishes no macOS or ARM build, so setup fails on other platforms.
- **Input is normalized.** Sequences are uppercased and `T` is read as `U`; returned sequences are the normalized ones.
- **Batched.** All sequences in a call are folded by one IPknot process and results keep input order.
- **Single sequences only.** IPknot's alignment input, structure constraints (`-c`) and custom energy parameter files (`-P`) are not exposed by this wrapper. The NUPACK probability model is omitted because the v1.1.0 release binary rejects it (`not supported yet`).
- **No free energy is reported.** IPknot's `-E` option segfaults in the v1.1.0 release binary on longer inputs (reproduced on a 262-nt RNA), so the wrapper does not pass it; use `viennarna-prediction` for nested-structure energies.
