<a href="https://bio-pro.mintlify.app/tools/structure-prediction/eternafold"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# EternaFold

> [!NOTE]
> **License:** EternaFold is open source and free for academic and commercial use under a BSD-3-Clause license. Please refer to [the license](https://github.com/eternagame/EternaFold/blob/master/LICENSE) for full terms.

## Overview

[EternaFold](https://github.com/eternagame/EternaFold), developed by Hannah Wayment-Steele, Rhiju Das and the Eterna project at Stanford, predicts RNA secondary structures and base-pairing probabilities. It uses the CONTRAfold probabilistic model with parameters retrained on high-throughput Eterna experiments, which makes its ensemble predictions (pair probabilities, unpaired probabilities) more accurate than those of thermodynamic packages on synthetic and messenger RNAs. It runs on CPU.

## Background

CONTRAfold ([Do et al., 2006](https://doi.org/10.1093/bioinformatics/btl246)) replaced measured nearest-neighbor free energies with a conditional log-linear model whose feature weights are learned from known structures. EternaFold ([Wayment-Steele et al., 2022](https://doi.org/10.1038/s41592-022-01605-0)) keeps that model and trains its weights with multitask learning on Eterna data: known single structures, the likelihood of chemical-mapping (SHAPE) profiles of more than 20,000 synthetic RNAs, and measured riboswitch affinities. On ensemble-oriented EternaBench tasks it was more accurate than the thermodynamic and learned packages it was compared with, and the gains carried over to external datasets such as full messenger RNAs and viral genomes.

EternaFold scores are not free energies. The partition function and Viterbi score are in the model's own log-likelihood units, so the wrapper reports the log partition coefficient rather than a kcal/mol energy. The default structure is the maximum expected accuracy (MEA) structure computed from the pair probabilities; the code also fixes a multiloop traceback bug in CONTRAfold and forbids hairpins shorter than three nucleotides.

## Tools

### EternaFold Secondary Structure Prediction (`eternafold-prediction`)

Folds each input RNA and returns its nested structure in dot-bracket notation, the natural log of its partition function, and optionally the sparse matrix of base-pairing probabilities.

#### Applications

Use this as a second, data-trained check next to `viennarna-prediction`, for example to confirm that a sequence designed to fold into a target dot-bracket structure also does so under EternaFold, to estimate how strongly each designed pair is formed from its pairing probability, or to compare predicted unpaired probabilities with chemical-mapping data.

#### Usage Tips

- **`estimator` chooses the decoder.** `mea` (default) and `centroid` decode the structure from the pair probabilities; `viterbi` returns the single highest-scoring structure, which is the closest analogue of a minimum-free-energy structure.
- **`gamma` (default `6.0`) trades sensitivity against specificity for `mea` and `centroid`.** Larger values predict more pairs, values at or below `1` predict fewer, more confident pairs. It has no effect with `viterbi`.
- **`return_pair_probabilities` (default `False`) adds the base-pair probability matrix.** Each result then lists every pair `(i, j)`, 1-indexed with `i < j`, whose probability is at least `pair_probability_cutoff` (default `1e-5`). The unpaired probability of a position is one minus the sum of its pair probabilities. Pair probabilities are unavailable with `viterbi`.
- **`log_partition_coefficient` is always returned.** It comes from the same model whichever decoder is used.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every EternaFold tool in this toolkit (`eternafold-prediction`).

- **Runs on CPU, Linux x86_64.** Setup clones the upstream v1.3.1 source and compiles `contrafold` with the upstream Makefile, whose flags target x86 SSE, so `g++`, `make` and `git` are needed and other architectures are unsupported. Setup checks the build by reproducing the README prediction for the hammerhead example.
- **Uses the EternaFoldParams.v1 parameters.** The CONTRAfold default parameters and the SHAPE-potential parameter set are not exposed, nor are chemical-mapping evidence, structure constraints or structure sampling.
- **Input is normalized.** Sequences are uppercased and `T` is read as `U`; `N` is accepted. Returned sequences are the normalized ones.
- **Nested structures only.** EternaFold does not predict pseudoknots; use `ipknot-prediction` for crossing pairs.
- **Cubic time.** All sequences in a call are folded by one `contrafold` process (plus one partition-function pass), and runtime grows with the cube of sequence length.
