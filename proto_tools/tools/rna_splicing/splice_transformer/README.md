<a href="https://proto.evodesign.org/docs/tools/rna-splicing/splice-transformer"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# SpliceTransformer

![SpliceTransformer](https://proto-bio.github.io/proto-assets/images/tool/splice_transformer/hero.png)

> [!NOTE]
> **License:** SpliceTransformer is open source and free for academic and commercial use under an Apache-2.0 license. Please refer to [the license](https://github.com/ShenLab-Genomics/SpliceTransformer/blob/main/LICENSE) for full terms.

## Overview

[SpliceTransformer](https://github.com/ShenLab-Genomics/SpliceTransformer) (SpTransformer) is a deep learning model from the Shen Lab that predicts [pre-mRNA splice sites](https://en.wikipedia.org/wiki/RNA_splicing) directly from genomic sequence with tissue-specific resolution. For each position in a target sequence it reports the probability of an acceptor (3' splice site) or donor (5' splice site) along with the predicted usage of that site across fifteen human tissues. This toolkit runs SpliceTransformer through two registered tools: a prediction tool returning per-position probabilities for the three splice-site classes and fifteen tissues, and a gradient tool adding their derivatives.

## Background

SpliceTransformer ([You et al., 2024](https://doi.org/10.1038/s41467-024-53088-6)) is a deep learning framework that predicts tissue-specific splicing from genomic sequence. The architecture combines convolutional encoders in the style of [SpliceAI](https://doi.org/10.1016/j.cell.2018.12.015) with a [Sinkhorn transformer](https://en.wikipedia.org/wiki/Transformer_(deep_learning_architecture)) attention module, which lets the model capture the long-range sequence interactions that influence splice site selection. The published work reports that SpliceTransformer outperforms all previous methods on splicing prediction. Applied to roughly 1.3 million variants in the [ClinVar](https://en.wikipedia.org/wiki/ClinVar) database, it attributes 60 percent of intronic and synonymous pathogenic mutations to splicing alterations, and it connects tissue-specific splicing changes to human disease in validations spanning brain disease cohorts and a diabetic nephropathy dataset.

The model evaluates a 1,000 nucleotide target region flanked by 4,000 nucleotides of genomic context on each side, and it returns a prediction for every position in the target region. The first three output channels form a softmax over the splice-site class of the position, namely neither site, acceptor, or donor. The remaining fifteen channels report the predicted usage of the position as a splice site in each of fifteen human tissues, derived from [Genotype-Tissue Expression (GTEx)](https://www.gtexportal.org/) data. The tissue channels are produced by an independent sigmoid for each tissue, so a position can be a confident splice site overall while being used in only a subset of tissues.

### Learning Resources

- [ShenLab-Genomics/SpliceTransformer](https://github.com/ShenLab-Genomics/SpliceTransformer) (Shen Lab). Official repository, containing the reference model definition and usage examples that this toolkit follows.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### SpliceTransformer Splicing Prediction (`splice-transformer-prediction`)

Predicts splice sites at single-nucleotide resolution across a batch of target sequences and reports tissue-specific usage for each predicted site. The tool accepts one or more 1,000 nucleotide target sequences, each paired with a 4,000 nucleotide left context and a 4,000 nucleotide right context drawn from the same genomic locus, and returns a probability tensor of shape `[batch, 1000, 18]`. The first three channels give the probability that a position is neither a splice site, an acceptor, or a donor, and the remaining fifteen channels give the predicted usage of that position as a splice site in each tissue.

#### Applications

This tool is appropriate for any analysis that begins with a genomic locus and asks where the splice sites are and how their usage differs between tissues. Representative applications include annotating candidate splice sites in a newly characterised gene, comparing predicted acceptor and donor usage between tissues such as brain and liver to identify tissue-specific isoforms, and screening a region for positions whose splicing behaviour is restricted to a particular tissue. The fifteen tissue channels make the tool well suited to studies of [alternative splicing](https://en.wikipedia.org/wiki/Alternative_splicing) where the tissue of interest is known in advance.

### SpliceTransformer Gradient (`splice-transformer-gradient`)

Reports SpliceTransformer's predicted splice-channel probabilities and their derivatives with respect to a relaxed distribution over the target region, one quantity at a time. Each requested term names an output channel (a splice class or a tissue) plus a span of target positions, and comes back with its own mean probability and its own raw gradient.

#### Applications

This is the differentiable form of SpliceTransformer prediction, intended as an objective inside a splice-engineering loop. An optimizer holds a relaxed distribution over the 1,000 bp target region, asks for the gradients, and combines them into whatever objective it wants (strengthening or weakening a splice site, or shifting tissue-specific usage), then steps the sequence accordingly. Setting `compute_gradient=False` turns it into a forward-only probability score for ranking candidates.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
