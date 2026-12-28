# Rule Set 3

## Toolkit Notes

- **Runs on CPU in an isolated Python 3.10 environment,** because the published package pins its training-era scikit-learn dependency.
- **Batched.** One call scores many contexts and results preserve input order.
- **Chaining from `crispr-guides-enumerate`.** Its `context_sequence` is this model's 30-nt window under the default flanks, but a candidate near an interval edge keeps a shorter context and flanks carry any non-ACGT reference bases. Filter to full-length ACGT contexts before scoring; both are rejected rather than silently scored.
- **Not available on Apple Silicon.** The pinned `lightgbm==3.3.5` ships no macOS arm64 wheel, so setup exits early instead of falling back to a source build. Linux and hosted execution use the published wheels.

## Tools

### Rule Set 3 On-Target Score (`rs3-score`)

- Supply the complete 30-nt context in the documented orientation; do not score an isolated 20-mer.
- Select the tracrRNA architecture that matches the experimental construct.
- Retain raw scores and model version in candidate provenance rather than interpreting the score as a calibrated success probability.
