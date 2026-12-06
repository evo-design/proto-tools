<a href="https://bio-pro.mintlify.app/tools/evaluation/answer"><img align="right" src="https://img.shields.io/badge/View_Docs-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="View Docs"></a><a href="examples/example.ipynb"><img align="right" src="https://img.shields.io/badge/Example_Notebook-2e7d32?style=flat-square&logo=data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHZpZXdCb3g9IjAgMCAyNCAyNCIgZmlsbD0ibm9uZSIgc3Ryb2tlPSJ3aGl0ZSIgc3Ryb2tlLXdpZHRoPSIyIiBzdHJva2UtbGluZWNhcD0icm91bmQiIHN0cm9rZS1saW5lam9pbj0icm91bmQiPjxwYXRoIGQ9Ik0yIDNoNmE0IDQgMCAwIDEgNCA0djE0YTMgMyAwIDAgMC0zLTNIMnoiLz48cGF0aCBkPSJNMjIgM2gtNmE0IDQgMCAwIDAtNCA0djE0YTMgMyAwIDAgMSAzLTNoN3oiLz48L3N2Zz4=" alt="Example Notebook"></a>

# Answer Check

> [!NOTE]
> **License:** Answer Check is open source and free for academic and commercial use under an MIT license. Please refer to [the license](https://github.com/evo-design/proto-tools) for full terms.

## Overview

Answer Check scores an answer against a known label, such as a measured value or a curated annotation. It is for questions whose answer has a reference value rather than one computed by a predictive model. One `mode` setting picks the comparison: normalized string or multiple-choice equality, set or position F1, numeric error, rank correlation, interval IoU, or RNA base-pair F1. It is pure Python, runs on CPU and is deterministic.

## Background

Each mode returns the same three fields. `correct` is `True` only for full agreement, or for `numeric` when the error is within `tol`. `score` is a float: 1.0 or 0.0 for `exact`, `choice` and `numeric`; F1 for `set_f1`, `position_f1` and `dot_bracket`; IoU for `interval_iou`; Spearman correlation for `ranking`. `details` holds the mode's other metrics.

| Mode | `answer` and `label` | `score` | Main `details` |
| --- | --- | --- | --- |
| `exact` | strings, numbers or booleans | 1.0 if equal | none |
| `choice` | one of `options` | 1.0 if equal | `in_options` |
| `set_f1` | arrays of strings or integers | F1 | `precision`, `recall` |
| `position_f1` | arrays of integers, or objects with `position` and every `match_keys` key | F1, matching within `tol` | `precision`, `recall`, `matched` |
| `numeric` | finite numbers | 1.0 if within `tol` | `absolute_error`, `relative_error`, `within` |
| `ranking` | arrays of distinct IDs, best first | Spearman | `kendall`, `top_k_overlap`, `missing`, `extra` |
| `interval_iou` | `[start, end]` integers, 1-indexed inclusive | IoU | `intersection`, `union` |
| `dot_bracket` | dot-bracket strings of equal length | base-pair F1 | `precision`, `recall`, `noncanonical_dropped` |

Strings are compared after collapsing whitespace, and lowercased unless `case_sensitive` is set. A wrong JSON type, or a malformed label or config, raises an error. A well-typed answer whose content cannot be scored scores 0 with `details["valid"] = False` and a `reason`. Examples are a reversed interval, repeated ranking IDs, or an unbalanced or wrong-length dot-bracket string.

This tool is original proto-tools code maintained by [Proto](https://github.com/evo-design/proto-tools).

## Tools

### Answer Check (`answer-check`)

Compares one `answer` with one `label` using the comparison `mode` selects, and returns `correct`, `score` and `details`.

#### Applications

Use this to grade knowledge or understanding questions that have a reference answer. Examples include a subcellular localization class, the set of residues in a binding site, splice-site positions, a measured melting temperature, a ranking of variants by measured activity, a promoter interval, or an RNA secondary structure.

#### Usage Tips

- **`numeric` needs `tol`.** `within` compares the absolute error with `tol`, or the relative error when `tol_type="relative"`. Relative error is `None` when the label is 0, and then only an exact answer is within tolerance.
- **`position_f1` matches each label position at most once.** An answer position matches a label position within `tol` (default 0), and the matching is the largest possible. Set `match_keys` to `["strand"]` or `["strand", "label"]` to require those keys to agree too. Elements are then objects such as `{"position": 120, "strand": "+"}`.
- **`ranking` scores the IDs both lists share.** Answer IDs that are not in the label are listed in `extra` and ignored. Label IDs left out of the answer are listed in `missing`. Set `k` for the top-k overlap.
- **`dot_bracket` reads `()`, `[]`, `{}` and `<>` as independent pair types**, so pseudoknots are scored. Set `canonical_only` and pass `sequence` to drop non-AU/GC/GU pairs from both structures first.
- **`choice` requires the label to be an option.** An answer outside `options` is scored wrong, with `in_options=False`.

## Toolkit Notes

<a href="https://bio-pro.mintlify.app/tools/guides/tool-persistence"><img src="https://img.shields.io/badge/Tool_Persistence_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Tool Persistence guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/device-management"><img src="https://img.shields.io/badge/Device_Management_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Device Management guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/parallel-execution"><img src="https://img.shields.io/badge/Parallel_Execution_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Parallel Execution guide"></a> <a href="https://bio-pro.mintlify.app/tools/guides/cloud-inference"><img src="https://img.shields.io/badge/Cloud_Inference_→-046e7a?style=flat-square&logo=readthedocs&logoColor=white" alt="Cloud Inference guide"></a>

These apply to every Answer Check tool in this toolkit (`answer-check`).

- **Runs on CPU, in process.** It is pure Python with no model, no environment and no external dependencies, and it is not deployed remotely.
- **Deterministic.** The same answer, label and config always give the same output; there is no seed.
