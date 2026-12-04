<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/toehold"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Toehold Switch

> [!NOTE]
> **License:** Toehold Switch has a GPL-3.0 license and may require explicit attribution when utilized. Please refer to [the license](https://github.com/midas-wyss/engineered-riboregulator-ML/blob/master/LICENSE.txt) for full terms.

## Overview

This toolkit wraps the two deep learning predictors of toehold switch function published together in 2020: the two-headed CNN of Valeri et al. from the Wyss Institute and MIT ([engineered-riboregulator-ML](https://github.com/midas-wyss/engineered-riboregulator-ML)), and the one-hot CNN and MLP of Angenent-Mari et al. ([CL_RNA_SynthBio](https://github.com/lrsoenksen/CL_RNA_SynthBio)). Given a switch sequence, they predict its fluorescence with the trigger present (ON) and absent (OFF).

## Background

A toehold switch is a riboregulator that hides a ribosome binding site and start codon in a hairpin. A trigger RNA that pairs with the single-stranded toehold opens the hairpin and switches on translation of the reporter. [Angenent-Mari et al. (2020)](https://doi.org/10.1038/s41467-020-18677-1) synthesized and measured about 90,000 toehold switches in *E. coli* with a GFP reporter, and [Valeri et al. (2020)](https://doi.org/10.1038/s41467-020-18676-2) trained their STORM CNN on the same library. The ON and OFF targets are normalized fluorescence; Angenent-Mari et al. additionally quantile-transform them to [0, 1] before training.

## Tools

### Toehold Switch ON/OFF (Valeri 2020) (`toehold-valeri`)

Scores 59-nt switch sequences with the figure 2 STORM model and returns its two heads, the predicted normalized ON and OFF fluorescence.

#### Applications

Use this to rank candidate toehold switches for a trigger, to screen redesigned switches, or as a learned activity oracle when designing switches.

#### Usage Tips

- **Give the 59-nt switch.** That is the 30-nt toehold and trigger-binding region, the 11-nt loop with the RBS (`AACAGAGGAGA` in the library), a 6-nt stem, `ATG` and a 9-nt stem, the dataset's `switch_sequence` column.
- **Higher ON and lower OFF is better.** Both are in the training data's 0-1 scale.

### Toehold Switch ON/OFF (Angenent-Mari 2020) (`toehold-angenentmari`)

Scores 148-nt ON-state constructs with a pre-trained one-hot network and returns predicted ON, OFF and ON-OFF.

#### Applications

Use this to compare switch designs in the context of their trigger and the library's reporter context, or as a second, independent oracle next to `toehold-valeri`.

#### Usage Tips

- **Give the full 148-nt construct.** It is `GGG` + 30-nt trigger + loop1 (`AACCAAACACACAAACGCAC`) + 59-nt switch + linker (`AACCTGGCGGCAGCGCAAAAGATGCG`) + post-linker (`TAAAGGAGAA`), the dataset's `seq_SwitchON_GFP` column, in which the trigger is the reverse complement of the first 30 nt of the switch.
- **`model_checkpoint` picks the network.** `cnn` (default) is the 1D CNN and `mlp` the multilayer perceptron.
- **Outputs are quantile-scaled.** The networks predict ON, OFF and ON-OFF in the [0, 1] units of the training set's quantile transform, which upstream fits to the data rather than ships, so they are not converted back to fluorescence. Compare them across constructs.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Toehold Switch tool in this toolkit (`toehold-valeri`, `toehold-angenentmari`).

- **Runs on CPU.** The models are small Keras networks, loaded with TensorFlow 2.15's bundled Keras 2 in a Python 3.11 environment; scoring tens of thousands of switches takes seconds.
- **Two licenses.** The Valeri model is GPL-3.0 and the Angenent-Mari models are MIT; see `license.yaml`.
- **Trained in one context.** Predictions describe the library's *E. coli* GFP reporter; other hosts, reporters or cell-free systems may behave differently.
