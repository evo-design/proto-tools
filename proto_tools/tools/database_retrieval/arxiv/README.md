<a href="https://proto.evodesign.org/docs/tools/database-retrieval/arxiv"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# arXiv

![arXiv](https://proto-bio.github.io/proto-assets/images/tool/arxiv/hero.png)

> [!NOTE]
> **License:** arXiv retrieves data from arXiv descriptive metadata, distributed under CC0-1.0 (public domain; no attribution required). The client wrapper code is MIT-licensed. Please refer to [the data terms](https://info.arxiv.org/help/api/tou.html) for full terms.

## Overview

[arXiv](https://arxiv.org/) is the open preprint server run by Cornell University for physics, mathematics, computer science, quantitative biology, and related fields. This toolkit exposes one tool, `arxiv-search`, which queries the arXiv API by title, author, abstract, or category and returns each preprint's versioned ID, title, authors, abstract, dates, categories, DOI and journal reference when present, and abstract and PDF links. It runs on CPU in process and needs only network access.

## Background

[arXiv](https://arxiv.org/) has distributed preprints since 1991 and now holds more than two million. Machine learning methods for biology, including many protein structure prediction and design models, often appear there first, in categories such as `q-bio.BM` (biomolecules), `q-bio.QM` (quantitative methods), and `cs.LG` (machine learning). Submissions are moderated but not peer reviewed. Each has an identifier such as `2504.00146`, and each revision adds a version suffix (`v1`, `v2`), so a citation can name the exact text that was read.

### Learning Resources

- [arXiv API user manual](https://info.arxiv.org/help/api/user-manual.html) (arXiv) - query syntax, field prefixes, and the Atom response format.
- [arXiv category taxonomy](https://arxiv.org/category_taxonomy) (arXiv) - category codes such as `q-bio.BM` and `cs.LG`.

## Tools

<a href="https://proto.evodesign.org/docs/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://proto.evodesign.org/docs/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

### arXiv Search (`arxiv-search`)

Searches arXiv and returns ranked hits with arXiv ID and version, title, authors, abstract, first and latest submission dates, categories, DOI, journal reference, author comment, and abstract and PDF URLs.

#### Applications

Use search to find machine learning and computational biology preprints, such as a design model's methods paper and its reported benchmarks, that journal databases index late or not at all.

## Hardware Compatibility

<table>
<tr><th align="left">Platform</th><th>Compatible</th><th align="left" width="100%">Notes</th></tr>
<tr><td>Linux&nbsp;x86_64</td><td align="center">✓</td><td></td></tr>
<tr><td>Linux&nbsp;aarch64</td><td align="center">✓</td><td></td></tr>
<tr><td>macOS&nbsp;arm64</td><td align="center">✓</td><td></td></tr>
</table>

– not yet tested on this platform. ✗ incompatible with this platform.
