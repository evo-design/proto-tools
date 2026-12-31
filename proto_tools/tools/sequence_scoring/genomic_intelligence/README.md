<a href="https://proto.evodesign.org/docs/tools/sequence-scoring/genomic-intelligence"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Genomic Intelligence

![Genomic Intelligence](https://proto-bio.github.io/proto-assets/images/tool/genomic_intelligence/hero.png)

> [!NOTE]
> **License:** Genomic Intelligence is a client for the hosted Genomic Intelligence API; inference runs on the vendor's service under Genomic Intelligence Terms of Service. Submitted sequences are transmitted to Genomic Intelligence. Attribution to Genomic Intelligence is required when results are redistributed. The client wrapper code is MIT-licensed. Please refer to [the service terms](https://docs.genomicintelligence.ai) for full terms. Research and development use. Not for clinical or diagnostic decisions.

> This toolkit was developed by [Genomic Intelligence](https://genomicintelligence.ai/).

## Overview

[Genomic Intelligence](https://genomicintelligence.ai) serves transformer DNA language models that score regulatory function directly from sequence. This toolkit exposes seven tools over its [`/v1` REST API](https://docs.genomicintelligence.ai): `gi-promoter` (promoter regions), `gi-splice` (donor and acceptor sites), `gi-enhancer` (enhancer activity), `gi-chromatin` (chromatin state), `gi-annotation` (de-novo transcripts), `gi-expression` (expression from a TSS window), and `gi-find-genes-and-predict-expression` (both, in one call). Inference runs on the vendor's service, so no weights are downloaded and no GPU is needed.

## Background

Sequence-to-function models predict regulatory readouts from DNA alone, without an assay. Genomic Intelligence hosts a family of them behind one API: promoter and enhancer classifiers, a splice-site model, a chromatin-state panel spanning accessibility, transcription-factor occupancy and histone marks, a structure-aware gene finder, and an expression model conditioned on experimental context. Each task is a separate published operation with its own request schema and its own minimum input length, so bounds are per task rather than global.

Every tool here is a thin HTTPS client. A request carries the sequence and the task's options; the service resolves which model version to run, so `model` is left unset by default and the alternatives are enumerable through `GET /v1/tasks/{task}/models`. Delivery is a per-request choice on every endpoint: omitting the `Prefer` header returns the result synchronously, while `respond_async` returns a job id to poll. Coordinates in tool outputs are 0-based with exclusive ends, following the genomics interval convention used elsewhere in `sequence_scoring` rather than the 1-based residue numbering used across the rest of proto-tools.

### Learning Resources

- [Genomic Intelligence API reference](https://docs.genomicintelligence.ai) (Genomic Intelligence) - endpoint documentation, worked examples, and the per-task input bounds.
- [OpenAPI document](https://api.genomicintelligence.ai/v1/openapi.json) (Genomic Intelligence) - the machine-readable contract: every field, bound, enum and status code.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### GI Promoter (`gi-promoter`)

Slides a promoter classifier across the sequence and returns the windows called as promoters, the contiguous regions they form, and the per-window probabilities behind both.

#### Applications

Use this to locate transcription start regions in unannotated sequence, or to score designed constructs for promoter strength inside an optimization loop. The per-window probabilities make it usable as a fitness signal rather than only a binary call.

### GI Splice Sites (`gi-splice`)

Predicts splice donor and acceptor sites, returning each site's span, class and score together with per-class counts.

#### Applications

Use this to locate exon boundaries in unannotated transcripts, to check whether a designed edit creates or destroys a splice site, or to screen variants for splice disruption.

### GI Enhancer Activity (`gi-enhancer`)

Scores developmental and housekeeping enhancer activity per window, following the STARR-seq split between the two programmes.

#### Applications

Use this to rank candidate enhancers, or as a dual-objective fitness function when designing regulatory elements that favour one programme over the other.

### GI Chromatin State (`gi-chromatin`)

Scores each window against a large panel of chromatin assays across many cell types, returning how many calls clear the threshold, per window and per assay category.

#### Applications

Use this to ask whether a sequence looks accessible, bound, or marked in a given cellular context, and to compare designed variants against a natural reference across many assays at once.

### GI Gene Annotation (`gi-annotation`)

Finds transcripts de novo in raw sequence with no reference, returning each transcript's bounds, strand, confidence score, and TSS and poly(A) positions.

#### Applications

Use this to annotate assembled contigs or synthetic constructs where no reference annotation exists, and to supply TSS positions to `gi-expression` when they are not known in advance.

### GI Gene Expression (`gi-expression`)

Predicts expression as log(TPM+1) from the sequence around a transcription start site, conditioned on a free-text description of the experimental context.

#### Applications

Use this to estimate the transcriptional output of a locus or a designed promoter under a stated cellular context, and as the objective in an expression-maximizing or expression-matching design loop.

### GI Find Genes and Predict Expression (`gi-find-genes-and-predict-expression`)

Runs annotation over a locus and then predicts expression for every gene found, centring each window on that gene's own TSS.

#### Applications

Use this when the TSS positions are not known in advance, annotating and scoring a whole locus in one call, rather than chaining `gi-annotation` into `gi-expression` yourself.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">✓</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
