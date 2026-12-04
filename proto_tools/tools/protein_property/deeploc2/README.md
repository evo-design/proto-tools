<a href="https://bio-pro.mintlify.app/tools/protein-property/deeploc2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepLoc 2.1

> [!NOTE]
> **License:** DeepLoc 2.1 is licensed under Custom (DTU Health Tech Academic Software License) and has restrictions around commercial use and may require explicit attribution when utilized. Model weights are not publicly distributed and must be requested from the provider. Please refer to [the license](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/) for full terms.
>
> DeepLoc 2.1 cannot be auto-downloaded and the license forbids redistribution, so to use this tool you must accept DTU's terms and download the software yourself from the **Downloads** tab of the [DeepLoc 2.1 service page](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/). A download link is e-mailed to you once approved. The license is free for publicly funded academic, educational, and research institutions; commercial use requires a separate license from <health-software@dtu.dk>. See [SETUP.md](SETUP.md) for setup steps. Please cite Ødum et al. (2024) and Thumuluri et al. (2022).

## Overview

[DeepLoc 2.1](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/), from DTU Health Tech, predicts where in a eukaryotic cell a protein resides, which sorting signals drive that localization, and how the protein associates with membranes. It classifies protein language model embeddings with attention-pooled ensembles. This toolkit wraps a locally staged DeepLoc 2.1 package and returns, for each sequence, the predicted compartments, sorting signals and membrane types together with the probability of every compartment and membrane type.

## Background

Most eukaryotic proteins are made in the cytosol and then sorted to one or more compartments by sequence signals: N-terminal signal peptides and transit peptides, transmembrane segments, nuclear localization and export signals, and peroxisomal targeting signals. Knowing where a protein goes constrains what it can do and which partners it meets, and many proteins occupy several compartments at once.

DeepLoc 2.0 ([Thumuluri et al., 2022](https://doi.org/10.1093/nar/gkac278)) framed localization as a multi-label problem over 10 compartments (cytoplasm, nucleus, extracellular, cell membrane, mitochondrion, plastid, endoplasmic reticulum, lysosome/vacuole, Golgi apparatus, peroxisome). It was trained on Swiss-Prot proteins with experimental localization evidence, using embeddings from ESM-1b or ProtT5-XL-UniRef50 and an attention pooling layer whose weights point at the residues that drove the call. A second head, trained on annotated sorting signals, names the signal types the attention highlights. DeepLoc 2.1 ([Ødum et al., 2024](https://doi.org/10.1093/nar/gkae237)) added a multi-label membrane-type head over four classes: peripheral, transmembrane, lipid-anchored and soluble. Each head is a five-fold ensemble with per-class decision thresholds tuned on validation data.

### Learning Resources

- [DeepLoc 2.1 service page](https://services.healthtech.dtu.dk/services/DeepLoc-2.1/) (DTU Health Tech): the webserver, output documentation, training data and the gated academic download.

## Tools

### DeepLoc 2.1 (`deeploc2-predict`)

Predicts, for each eukaryotic protein sequence, its subcellular compartments, the sorting signals behind them, its membrane association types, and the probability of each of the 10 compartments and 4 membrane types.

#### Applications

Use this to check that a designed protein will reach its intended compartment, for example that a secreted enzyme is called `Extracellular` with a `Signal peptide`, that a cytosolic design carries no accidental targeting signal, or that a membrane protein design is called `Transmembrane`. The per-compartment probabilities are smooth scores suitable as filters or objectives.

#### Usage Tips

- **Read the labels, not only the argmax.** DeepLoc 2.1 is multi-label: a protein can be called in several compartments (for example `Cytoplasm` and `Nucleus`). Each class has its own decision threshold, so a probability of 0.5 can be a positive call for one compartment and a negative one for another. When no compartment (or membrane type) clears its threshold, DeepLoc reports the one closest to its threshold.
- **`model` trades speed for accuracy.** `Fast` (default) embeds with ESM-1b (650M parameters) and is the high-throughput choice. `Accurate` embeds with ProtT5-XL-UniRef50 (3B parameters, about 32 GB of memory) and is reported as slightly more accurate. The two give different probabilities, so do not mix them within one comparison.
- **Long sequences are clipped in the middle.** `Fast` keeps the first and last 511 residues of a protein longer than 1,022, and `Accurate` the first and last 2,000 of one longer than 4,000, matching the DeepLoc command line.
- **Eukaryotes only.** DeepLoc was trained on eukaryotic proteins. For bacterial or archaeal signal peptides use SignalP 6.0.
- **Use a GPU for more than a handful of sequences.** The tool defaults to `device="cuda"` and also runs on `"cpu"`. The first call on a host downloads the embedding backbone (ESM-1b, about 7.3 GB, or ProtT5-XL) into the toolkit's cache.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Gated software, and local-only by license.** DTU gates the DeepLoc 2.1 download behind per-user registration, so the package is provisioned by hand once; nothing from DTU is fetched at run time. The academic license is non-transferable and forbids giving the software to third parties, so the tool is registered `local_only` and cannot run on a remote or hosted worker. Stage the extracted `deeploc2_package` directory in the managed cache, or point `DEEPLOC2_HOME` (or `PROTO_DEEPLOC2_WEIGHTS_DIR`) at it; see [SETUP.md](SETUP.md). An unconfigured host skips cleanly, and a path that is set but wrong fails fast.
- **Matches the `deeploc2` command line.** The environment build installs the staged package unchanged, and the worker runs the package's own prediction routine, with the same clipping, thresholds and output, and parses the results table it writes. The only difference is that the embedding model and classifier ensembles stay loaded between calls instead of being rebuilt per run. Probabilities are rounded to four decimals, as DeepLoc writes them.
- **Deterministic and cacheable.** No sampling is involved, so the same sequences and settings always give the same predictions. The tool is registered `cacheable=True` and declares no seed.
