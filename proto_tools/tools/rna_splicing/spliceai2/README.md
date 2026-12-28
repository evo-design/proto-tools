<a href="https://proto.evodesign.org/docs/tools/rna-splicing/spliceai2"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# SpliceAI2

![SpliceAI2](https://proto-bio.github.io/proto-assets/images/tool/spliceai2/hero.png)

> [!NOTE]
> **License:** SpliceAI2 is licensed under Custom (SpliceAI2 Model Terms of Use) and has restrictions around commercial use and may require explicit attribution when utilized. Model weights are gated and require accepting the provider's terms and authenticating with a HuggingFace token. Please refer to [the license](https://github.com/Illumina/SpliceAI2/blob/main/LICENSE) for full terms.
>
> SpliceAI2 (code, weights, and precomputed scores) may only be used for non-commercial purposes by, or on behalf of, non-commercial organizations such as universities, academic research institutions, and government entities. Hosting, managed services, redistribution, and third-party access are prohibited, and any publication using its output must cite the SpliceAI2 manuscript. For commercial licensing, contact Illumina at AI_licensing@illumina.com.

## Overview

[SpliceAI2](https://github.com/Illumina/SpliceAI2) is Illumina's successor to [SpliceAI](https://github.com/Illumina/SpliceAI): a deep learning model that predicts, from DNA sequence alone, how often each splice site is used, which donor/acceptor pairs are joined into junctions, and which full-length transcripts result. This toolkit wraps two tools: `spliceai2-score` for variant splice-effect scoring against a reference genome and `spliceai2-predict` for per-position splice usage, junction, and transcript prediction on any sequence.

## Background

[Pre-mRNA splicing](https://en.wikipedia.org/wiki/RNA_splicing) removes introns and joins exons at donor (5') and acceptor (3') splice sites, and [alternative splicing](https://en.wikipedia.org/wiki/Alternative_splicing) lets one gene produce many transcript isoforms. Variants that create, weaken, or destroy splice sites are a major cause of genetic disease, often deep in introns where exome sequencing does not look. Illumina's original SpliceAI ([Jaganathan et al., 2019](https://doi.org/10.1016/j.cell.2018.12.015)) became a standard tool for finding these variants, but it answers one question per position: is it a splice site? It does not say how strongly a site is used, which sites are joined, or what transcript results.

SpliceAI2 ([Jaganathan et al., 2026](https://assets.illumina.com/content/dam/illumina-marketing/images/genomics-research/articles/spliceai2/SpliceAI2.pdf)) is Illumina's successor, built to answer those questions quantitatively. From about 200 kb of genomic sequence it predicts the **usage** of each splice site, the usage of each **splice junction** (the intron joining a donor to an acceptor), and the complete **transcripts** these imply. Its training set is more than 100 times larger than SpliceAI's: 314,745 RNA-seq samples across human and nine other mammals (more than 46 million observed junctions after filtering), together with 330 ENCODE long-read samples that show which full transcripts cells actually make. A species channel tells the single network which genome it is reading.

Internally, a stack of dilated convolutional blocks reads the sequence at progressively wider scales to predict donor and acceptor usage across the central 65,536 bp. The 1,024 strongest candidate sites are then paired to predict junction usage, and these site and junction scores form a splice graph whose highest-scoring paths are the predicted transcripts. The model has about 13 million parameters, and the release averages two trained checkpoints.

To score a variant, SpliceAI2 compares predictions for the reference and alternate alleles and reports the ten largest gains and losses in donor, acceptor, and junction usage, plus a single `summary_score` in [0, 1]. In Illumina's benchmarks it outperformed SpliceAI, Pangolin, and AlphaGenome, most clearly on cryptic splice variants deep in introns (auPRC 0.77 versus 0.66 for SpliceAI on GTEx). Eight of its output fields map one-to-one onto SpliceAI's delta scores and positions (`DS_DG`, `DS_DL`, `DS_AG`, `DS_AL`, `DP_*`), so existing SpliceAI pipelines translate directly.

This toolkit runs the released multispecies ensemble. The tissue-specific and disease-state models described in the manuscript are not publicly released.

### Learning Resources

- [Introducing SpliceAI2](https://www.illumina.com/science/genomics-research/articles/introducing-spliceai2--the-next-generation-of-splicing-and-trans.html) (Illumina) - accessible overview of the three prediction levels, the training data, and benchmark results against SpliceAI, Pangolin, and AlphaGenome.
- [SpliceAI2 repository](https://github.com/Illumina/SpliceAI2) (Illumina) - source, the reference variant-scoring CLI, output column definitions, and the transcript-decoding recipe this wrapper mirrors.
- [SpliceAI2 manuscript](https://assets.illumina.com/content/dam/illumina-marketing/images/genomics-research/articles/spliceai2/SpliceAI2.pdf) (Jaganathan et al., 2026) - architecture, training setup, and variant-effect benchmarks.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### SpliceAI2 Variant Scoring (`spliceai2-score`)

Scores genetic variants (chromosome, 1-based position, ref, alt, gene strand) for splice-altering effects, returning the ten strongest donor, acceptor, and junction gains and losses per variant and a headline `summary_score`. Reads each variant's sequence context from a reference genome.

#### Applications

Use this to triage candidate variants from a sequencing study for splicing impact, including deep-intronic variants that create new splice sites, or to rank variants of uncertain significance where a coding effect is absent. The TSV export uses the column layout of the upstream `.spliceai2` output, so existing downstream scripts can read it.

### SpliceAI2 Splice and Transcript Prediction (`spliceai2-predict`)

Predicts per-position donor and acceptor usage along one or more sense-strand DNA sequences, the junctions between candidate splice sites, and the highest-scoring decoded transcripts. No reference genome is needed.

#### Applications

Use this to map the splice-usage landscape of a gene or locus, to see which junctions and isoforms a sequence is predicted to produce, or to compare reference and edited versions of a sequence (predict each separately and diff the outputs). It also suits designed constructs, minigenes, and saturation scans where no genome coordinates exist.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">–</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
