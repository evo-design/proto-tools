<a href="https://bio-pro.mintlify.app/tools/protein-property/deepstabp"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepSTABp

> [!NOTE]
> **License:** DeepSTABp is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/CSBiology/deepStabP/blob/main/LICENSE) for full terms.
>
> - ProtT5-XL-UniRef50 embeddings, MIT ([ProtTrans license](https://github.com/agemagician/ProtTrans/blob/master/LICENSE)).

## Overview

DeepSTABp, from the Computational Systems Biology group at RPTU Kaiserslautern ([CSBiology/deepStabP](https://github.com/CSBiology/deepStabP)), predicts a protein's melting temperature (Tm) from its amino acid sequence. It combines a protein language model embedding with the source organism's growth temperature and the measurement setting (cell lysate or intact cells), so a Tm can be estimated for proteins and species that no thermal proteome profiling experiment has covered.

## Background

Thermal stability shapes whether a protein folds, functions and survives purification or industrial conditions. Proteome-wide melting temperatures are measured by thermal proteome profiling, a mass-spectrometry readout of [thermal denaturation](https://en.wikipedia.org/wiki/Thermal_shift_assay) across the proteome, which is costly and covers few species. DeepSTABp ([Jung et al., 2023](https://doi.org/10.3390/ijms24087444)) learns Tm from such measurements: each sequence is embedded with ProtT5-XL-UniRef50 ([Elnaggar et al., 2022](https://doi.org/10.1109/TPAMI.2021.3095381)) by averaging the encoder's last hidden state over residues, and a multilayer perceptron combines that 1024-dimensional vector with small learned encodings of the growth temperature and of the lysate or cell condition to regress Tm.

The model predicts one Tm per protein. It does not resolve per-residue stability or mutation effects, and its training data come from thermal proteome profiling, so its predictions describe proteome-scale apparent melting points rather than purified-protein calorimetry.

## Tools

### DeepSTABp Melting Temperature (`deepstabp-predict`)

Predicts a melting temperature in °C for each input protein sequence under one growth temperature and measurement condition.

#### Applications

Rank designed or natural sequences by predicted thermal stability, screen enzyme candidates for thermostable variants, or compare orthologs across organisms, alongside a second stability predictor trained on different labels.

#### Usage Tips

- **Set `growth_temperature` to the source organism's optimum.** The default is 22 °C, the DeepSTABp web server's default. Predicted Tm rises with growth temperature, so a thermophile's protein scored at 22 °C is underestimated. The value is an integer in °C, matching the upstream API.
- **`measurement_condition` picks the experimental setting.** `"lysate"` (the default) predicts Tm as measured in cell lysate and `"cell"` as measured in intact cells.
- **Ambiguous residues are read as X.** B, Z, U, O and J are rewritten to X before embedding, as the upstream web server does. Lowercase letters are upper-cased.
- **`batch_size=1` reproduces upstream exactly.** Upstream embeds one sequence at a time. Larger batches pad the shorter sequences, which shifts Tm by small floating-point amounts.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every DeepSTABp tool in this toolkit (`deepstabp-predict`).

- **GPU recommended; the encoder is large.** The first run downloads ProtT5-XL-UniRef50 (an 11 GB checkpoint, of which only the encoder is kept) into the toolkit's Hugging Face cache, plus the 80 MB DeepSTABp checkpoint. Inference runs in float32 and also works on `device="cpu"`, more slowly.
- **Predictions are deterministic.** The model has no sampling, so identical inputs and settings return identical values.
