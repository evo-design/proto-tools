<a href="https://bio-pro.mintlify.app/tools/protein-property/deeptmhmm"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# DeepTMHMM 2

> [!NOTE]
> **License:** DeepTMHMM 2 is licensed under Custom (DeepTMHMM 2 academic-use terms) and has restrictions around commercial use and may require explicit attribution when utilized. Please refer to [the license](https://github.com/fteufel/DeepTMHMM2/blob/526f6c60f93c0868c7315413da8e669d12373cc3/README.md) for full terms.

## Overview

[DeepTMHMM 2](https://github.com/fteufel/DeepTMHMM2), from the University of Copenhagen, DTU and BioLib, predicts membrane-protein topology from sequence alone. Per residue it labels signal and transit peptides, transmembrane helices, beta-barrel strands, reentrant loops, interfacial helices and the side of the membrane each loop faces. It also calls the protein's structural type and its membrane environment (17 types). Its upstream terms allow academic use only.

## Background

Alpha-helical and beta-barrel [transmembrane proteins](https://en.wikipedia.org/wiki/Transmembrane_protein) make up roughly a quarter of most proteomes. Knowing which segments cross the membrane, and which loops face which side, constrains their function, their antibody and drug accessibility, and their design. DeepTMHMM ([Hallgren et al., 2022](https://doi.org/10.1101/2022.04.08.487609)) decoded a protein language model's embeddings with a conditional random field whose grammar only allows physically plausible topologies. DeepTMHMM 2 ([Teufel et al., 2026](https://doi.org/10.64898/2026.08.24.746435)) moves to ESM-2 (650M) embeddings, adds transit peptides, reentrant and interfacial segments, and a membrane-type head. Predictions are made by an ensemble of five topology models and five membrane-type models.

## Tools

### DeepTMHMM 2 Topology (`deeptmhmm-topology`)

Predicts a topology label for every residue of each protein. From those labels it derives the protein's structural type (`Globular`, `Globular + SP`, `Globular + TP`, `Alpha TM`, `Alpha TM + SP`, `Alpha TM + TP` or `Beta Barrel`) and its segments, as 1-indexed inclusive ranges. For transmembrane proteins, it also gives the predicted membrane type(s) and every membrane type's probability. Each prediction reports the number of transmembrane segments (helices plus beta strands) and the fraction of residues inside them.

#### Applications

- Check that a designed membrane protein keeps the intended number of helices and their orientation.
- Flag unintended hydrophobic transmembrane-like stretches in a soluble design.
- Locate signal and transit peptides before choosing expression constructs.
- Annotate topology across large sequence sets.

#### Usage Tips

- **Topology characters.** In the `topology` string, `S` is a signal peptide, `>` a transit peptide, `M` a transmembrane helix, `B` a beta strand, `R` a reentrant loop and `F` an interfacial helix.
  - Non-membrane residues of a transmembrane protein use membrane-specific side characters. For example, `E`/`e` are the cytoplasmic/extracellular sides of the eukaryotic plasma membrane.
- **`simplify_io` gives generic side labels.** Set it to `True` to label every side as `I` (inside) or `O` (outside), which is easier to compare across proteins. Non-transmembrane proteins always use `I`/`O`.
  - Upstream defines "outside" as the side that can carry a signal peptide, so for organelle membranes "inside" may not be the side you expect. Segment names spell out the side, for example `Cytoplasmic` or `Lumenal`.
- **Use `segments` for coordinates.** Segment boundaries are already 1-indexed and inclusive. `num_tm_segments` counts `TMhelix` and `Beta sheet` segments, as upstream's GFF3 "Number of predicted TMRs" line does.
- **Membrane types are multi-label.** `membrane_types` lists every type above its own empirical threshold. It is empty, and all probabilities are zero, for proteins predicted to be globular.
- **Only the 20 canonical amino acids are accepted.** Lowercase input is uppercased. Sequences longer than 1,022 residues are embedded in chunks, as upstream does.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

- **Academic use only.** See the license callout above. This is DeepTMHMM 2, not the DeepTMHMM 1.0 academic package or the BioLib web service, whose outputs differ.
- **GPU recommended.** ESM-2 650M runs on a GPU by default (`device="cuda"`). `device="cpu"` works, but it is slow for long proteins.
- **Weights.** `setup.sh` downloads the ten DeepTMHMM 2 checkpoints (about 130 MB) from GitHub at a pinned commit and verifies their checksums. fair-esm downloads the ESM-2 650M backbone (about 2.5 GB) into the toolkit's model cache on first use.
- **Runs the upstream `dtm2` command line.** At the pinned commit, upstream's Python API (`DeepTMHMM2.predict`) mishandles the per-model topology lists and labels every protein `Globular`, so the worker writes a FASTA and runs `dtm2` instead. Results are identical to running `dtm2` yourself. It batches sequences by length under mixed-precision autocast on GPU.
- **Membrane-type probabilities have 2 decimals.** `dtm2` rounds them before writing its output.
