<a href="https://bio-pro.mintlify.app/tools/protein-property/signalp6"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# SignalP 6.0

> [!NOTE]
> **License:** SignalP 6.0 is licensed under Custom (DTU Health Tech Academic Software License) and has restrictions around commercial use and may require explicit attribution when utilized. Model weights are not publicly distributed and must be requested from the provider. Please refer to [the license](https://services.healthtech.dtu.dk/services/SignalP-6.0/) for full terms.
>
> SignalP 6.0 cannot be auto-downloaded and the license forbids redistribution, so to use this tool you must accept DTU's terms and download the software yourself from the **Downloads** tab of the [SignalP 6.0 service page](https://services.healthtech.dtu.dk/services/SignalP-6.0/). A download link is e-mailed to you once approved. The license is free for publicly funded academic, educational, and research institutions; commercial use requires a separate license from <health-software@dtu.dk>. See [SETUP.md](SETUP.md) for setup steps. Please cite Teufel et al. (2022).

## Overview

[SignalP 6.0](https://services.healthtech.dtu.dk/services/SignalP-6.0/), from DTU Health Tech, predicts whether a protein carries an N-terminal signal peptide, which of the five known types it is, and where signal peptidase cleaves it. A protein language model with a conditional random field reads the first 70 residues. This toolkit wraps a locally staged SignalP 6.0 package and returns per-type probabilities and a 1-indexed cleavage site for each sequence.

## Background

Signal peptides are short N-terminal sequences that target a protein for translocation across or into a membrane: the endoplasmic reticulum in eukaryotes, the plasma membrane in prokaryotes. They are removed by a signal peptidase, so the mature protein starts after the cleavage site. Signal peptides differ by the translocation pathway (Sec or Tat) and by the peptidase that removes them (SPase I, II or III). This gives five types: Sec/SPI, the classic secretory signal; Sec/SPII, lipoprotein signals that put a lipid-modified cysteine at the new N-terminus; Tat/SPI and Tat/SPII, for proteins exported folded through the twin-arginine pathway; and Sec/SPIII, the prepilin-like signals of type IV pili.

SignalP 6.0 ([Teufel et al., 2022](https://doi.org/10.1038/s41587-021-01156-3)) was the first SignalP to predict all five types. It fine-tunes a protein language model (ProtBERT) and decodes it with a conditional random field. Each residue is labelled with the region of the signal peptide it falls in (n-, h- or c-region, or the twin-arginine motif), and the cleavage site follows from the labels. Because the language model generalizes from sequence alone, the authors report better accuracy than SignalP 5.0, most of all for the rare types and for metagenomic proteins far from any training example. The distributed **fast** mode is a distilled version of the full model ensemble that approximates its performance at a fraction of the cost. The full ensemble is a separate DTU download, offered in two modes, `slow` and `slow-sequential`.

### Learning Resources

- [SignalP 6.0 service page](https://services.healthtech.dtu.dk/services/SignalP-6.0/) (DTU Health Tech): the webserver, output-format documentation, the training data, and the gated academic download.
- [fteufel/signalp-6.0](https://github.com/fteufel/signalp-6.0): the training code and benchmark data (no trained weights).

## Tools

### SignalP 6.0 (`signalp6-predict`)

Predicts, for each protein sequence, the most probable signal peptide type (`OTHER`, `SP`, `LIPO`, `TAT`, `TATLIPO` or `PILIN`), the probability of every type, and the cleavage site with its probability.

#### Applications

Use this to check that a designed secreted protein, antibody or enzyme carries a working secretion signal, to confirm that a cytosolic design does not carry an accidental one, or to annotate where the mature chain of a natural protein begins before you fold or express it. `signal_peptide_probability` (one minus `P(OTHER)`) is a smooth score for whether a sequence is targeted for secretion, which makes it suitable as a filter or objective.

#### Usage Tips

- **Set `organism` to match the sequences.** `eukarya` limits predictions to Sec/SPI, the only type eukaryotes use, by merging the other types into it and reporting only `OTHER` and `SP`. `other` (the default) covers archaea and Gram-positive and Gram-negative bacteria, and reports all six probabilities. The tokens the model sees are identical for both, so the setting only changes the post-processing.
- **`cleavage_site` is the last residue of the signal peptide, 1-indexed.** Signal peptidase cuts between `cleavage_site` and `cleavage_site + 1`, so the mature protein is `sequence[cleavage_site:]` in Python slicing. For lipoprotein types (`LIPO`, `TATLIPO`) the next residue is the lipid-modified cysteine. Both cleavage fields are `None` when the prediction is `OTHER`.
- **Only the first 70 residues are read.** The model was traced with a fixed 70-residue window, so anything after it cannot change the prediction. Pass the N-terminus of the full precursor, not a mature chain or a fragment.
- **`mode` selects a model you must have staged.** Each DTU download includes one mode. `fast` is the default and the one most users have; `slow` and `slow-sequential` raise an error naming the missing weights file unless you added that mode's package.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Gated software, and local-only by license.** DTU gates the SignalP 6.0 download behind per-user registration, so the package is provisioned by hand once; nothing is fetched at run time. The academic license is non-transferable and forbids giving the software to third parties, so the tool is registered `local_only` and cannot run on a remote or hosted worker. Stage the extracted `signalp-6-package` directory in the managed cache, or point `SIGNALP6_HOME` (or `PROTO_SIGNALP6_WEIGHTS_DIR`) at it; see [SETUP.md](SETUP.md). An unconfigured host skips cleanly, and a path that is set but wrong fails fast.
- **The staged package runs unchanged on PyTorch 1.13.** SignalP 6.0 does not support PyTorch 2, so its environment pins PyTorch 1.13.1. The environment build installs the package's code from your staged copy without modifying it, and the model weights are read from the staged copy at run time.
- **CPU only.** The distributed TorchScript weights are traced for CPU. DTU's GPU conversion rewrites the model files, so it is not applied here. The worker uses up to 8 threads, which is SignalP's own default, capped at the CPUs available to it. `batch_size` changes speed and memory, never the predictions.
- **Matches the `signalp6` command line.** The worker calls the package's own prediction and post-processing functions in the same order as `signalp6`, including resolving conflicts between the Viterbi path and the marginal probabilities. It skips only the output-file writing and plotting. The reported probabilities are unrounded, whereas the command line rounds them to six decimals in `prediction_results.txt`.
- **Deterministic and cacheable.** No sampling is involved, so the same sequences and settings always give the same predictions. The tool is registered `cacheable=True` and declares no seed. `signalp_version` records the staged package version.
