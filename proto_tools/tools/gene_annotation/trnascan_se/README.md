<a href="https://bio-pro.mintlify.app/tools/gene-annotation/trnascan-se"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# tRNAscan-SE

> [!NOTE]
> **License:** tRNAscan-SE has a GPL-3.0 license. Please refer to [the license](https://github.com/UCSC-LoweLab/tRNAscan-SE/blob/master/LICENSE) for full terms.

## Overview

[tRNAscan-SE](https://github.com/UCSC-LoweLab/tRNAscan-SE), from Todd Lowe's laboratory at UC Santa Cruz, is the standard program for finding transfer RNA genes in genomic DNA. For each predicted tRNA it reports the location and strand, the anticodon and the amino-acid isotype it implies, any intron, the cloverleaf secondary structure, a covariance-model bit score, and whether the gene looks like a pseudogene.

## Background

tRNAs fold into a conserved cloverleaf whose anticodon loop decodes one codon family, so a tRNA gene is defined by structure more than by sequence. tRNAscan-SE 2.0 ([Chan et al., 2021](https://doi.org/10.1093/nar/gkab688)) searches with [Infernal](http://eddylab.org/infernal/) covariance models trained on curated tRNAs of each domain of life: a fast HMM filter proposes candidates, a general tRNA CM scores them, and the anticodon at the predicted anticodon loop sets the isotype. Version 2.0 adds isotype-specific CMs for every amino acid, which score how well the whole body of the tRNA matches each isotype. A mismatch between the anticodon isotype and the best isotype model points to a mis-charged, suppressor or engineered tRNA. Secondary-structure and score features also flag likely pseudogenes such as SINE-derived tRNA fragments.

### Learning Resources

- [tRNAscan-SE web server and documentation](https://lowelab.ucsc.edu/tRNAscan-SE/) (Lowe Lab, UCSC) - search modes, output column definitions and the pseudogene filter.
- [GtRNAdb](https://gtrnadb.ucsc.edu/) (Lowe Lab, UCSC) - tRNAscan-SE predictions for thousands of genomes, useful as reference tRNA sets.

## Tools

### tRNAscan-SE (`trnascan-se-scan`)

Predicts tRNA genes in each input sequence. Returns, per sequence, the predicted tRNAs with coordinates, strand, isotype, anticodon and its coordinates, intron bounds, general and isotype-specific bit scores, pseudogene note, tRNA sequence and bracket-notation structure.

#### Applications

Use this to annotate the tRNA genes of a genome or contig, or to check a designed or generated tRNA: that it is called a tRNA at all, that its anticodon and isotype are the requested ones, and that the best isotype-specific model agrees with the anticodon. Suppressor tRNAs (anticodon CUA, UUA or UCA) are reported with isotype `Sup`, and the isotype-specific scores then show which amino-acid body the tRNA carries.

#### Usage Tips

- **Choose `search_mode` for the organism.** The default `eukaryotic` matches upstream; use `bacterial` or `archaeal` for prokaryotic sequences, whose models differ, `general` when the source is unknown, and `mito_mammal`/`mito_vert` for vertebrate mitochondrial tRNAs. Only the `eukaryotic`, `bacterial` and `archaeal` modes run the isotype-specific models; `general`, mitochondrial and `organellar` modes leave `isotype_model` and `isotype_scores` empty.
- **`score_threshold` (default 20 bits) sets what counts as a tRNA.** Real cytosolic tRNAs usually score well above 50 bits; low scores with a `pseudo` note are typically pseudogenes or fragments.
- **Compare `isotype` with `isotype_model`.** `isotype` comes from the anticodon alone; `isotype_model` is the best-scoring isotype-specific model, with every model's score in `isotype_scores`.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every tRNAscan-SE tool in this toolkit (`trnascan-se-scan`).

- **Runs on CPU only.** tRNAscan-SE 2.0.12 and Infernal are installed from bioconda, with the tRNA models bundled; no downloads happen at run time. `num_threads=0` (the default) uses every CPU the process may run on.
- **Coordinates are 1-indexed and inclusive, as tRNAscan-SE reports them.** On the minus strand `start` is greater than `end`; `anticodon_start`/`anticodon_end` and the intron bounds are positions on the input sequence.
- **Sequences are labeled `seq_0`, `seq_1`, ... in input order.** `U` is written as `T` before the search.
