<a href="https://bio-pro.mintlify.app/tools/sequence-scoring/probound"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# ProBound

> [!NOTE]
> **License:** ProBound uses GPL-3.0 for code and Custom (MotifCentral, no license stated) for model weights and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to the [code license](https://github.com/BussemakerLab/ProBoundTools/blob/a79b75f0c08cac461fb438186b81882cdff599d0/LICENSE) and [model weights license](https://motifcentral.org/) for full terms.

## Overview

[ProBound](https://github.com/RubeGroup/ProBound) from the [Bussemaker Lab](https://bussemakerlab.org/) fits biophysical models of transcription factor binding to SELEX and related sequencing data, and [ProBoundTools](https://github.com/BussemakerLab/ProBoundTools) applies those models to new sequences. This toolkit scores DNA with any ProBound scoring model, including the 874 models of the MotifCentral v1.0.0 catalog.

## Background

Position weight matrices summarise binding sites as letter frequencies. ProBound ([Rube et al., 2022](https://doi.org/10.1038/s41587-022-01307-0)) instead learns a free-energy matrix whose exponentiated score is the relative equilibrium binding constant of a site, by modelling every round of a multi-round [SELEX](https://en.wikipedia.org/wiki/Systematic_evolution_of_ligands_by_exponential_enrichment) experiment, including the library design and non-specific binding. The resulting models predict relative affinity over several orders of magnitude, including for low-affinity sites that frequency-based motifs score poorly.

ProBoundTools' `bindingModeScores` (sum) slides the model across every offset on both strands of a sequence and sums the relative affinities. At low protein concentration this sum is proportional to the expected occupancy of the whole sequence, so it compares sequences with several weak sites and sequences with one strong site on the same scale.

### Learning Resources

- [MotifCentral](https://motifcentral.org/) (Bussemaker Lab) - browsable catalog of ProBound models with their source experiments; fit IDs used here come from its v1.0.0 release.
- [ProBound repository](https://github.com/RubeGroup/ProBound) (Rube Lab) - the model-fitting code and documentation of the model JSON format.

## Tools

### ProBound Binding Affinity (`probound-affinity`)

Scores DNA sequences under one ProBound model and returns the predicted relative affinity summed over all offsets and both strands for each sequence.

#### Applications

Use this to rank designed or variant binding sites for a transcription factor, to estimate the effect of a mutation on affinity, or to compare the predicted occupancy of promoters or enhancers by one factor.

#### Usage Tips

- **`model_checkpoint` takes a MotifCentral fit ID or a model file.** A string of digits is looked up in the MotifCentral v1.0.0 catalog that setup downloads (for example `"12715"`, human CTCF). Anything else is read as a path to a ProBound scoring-model JSON, such as one written by ProBoundTools `writeModel`.
- **Affinities are relative.** Values are comparable between sequences scored with the same model, not between models. Compare log ratios to a reference sequence rather than raw values across factors.
- **Longer sequences have more offsets.** The sum grows with length even without a specific site, so compare sequences of similar length or subtract a background sequence of the same length.
- **Only A, C, G and T are accepted.** ProBoundTools' `addNScoring()` mode for `N` changes the scores of sequences longer than the binding site at the pinned commit, so it is not used and `N` is rejected. Replace masked positions with a fixed base.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every ProBound tool in this toolkit (`probound-affinity`).

- **Runs on CPU in Java.** Setup installs OpenJDK 11 and Maven from conda-forge and builds ProBoundTools from a pinned commit. Each call starts the JVM once per distinct sequence length.
- **The model catalog has no stated license.** MotifCentral v1.0.0 is published without license terms, so treat commercial use and redistribution of its models as restricted, and cite the source study listed in each fit's metadata.
- **Single-binding-mode models, 6 significant digits.** Scores come from ProBoundTools `bindingModeScores` (sum), which prints six significant digits. Every MotifCentral fit has one specific binding mode; a model file with several is rejected with an error rather than combined.
- **Models are read offline.** The MotifCentral v1.0.0 catalog (1.4 MB) is downloaded once into the model cache and checksum-verified, so fit IDs resolve without contacting motifcentral.org and always give the v1.0.0 model.
