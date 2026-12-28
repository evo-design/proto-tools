# MinCED

## Toolkit Notes

These apply to every MinCED tool in this toolkit (`minced-crispr`).

- **Runs on CPU only.** MinCED is a Java program. The standalone install bundles a Java runtime alongside the `minced` program. There is no GPU acceleration to enable, and runtime is seconds per typical bacterial genome.
- **Self-contained after install.** The standalone `setup.sh` downloads the `minced` program once. Subsequent runs need no network access and no model weights or reference databases.
- **Sequences are processed one at a time.** The wrapper iterates over `inputs.sequences` sequentially rather than parallelizing across them. For large batches, run independent calls in parallel from the caller side.

## Tools

### MinCED CRISPR Array Detection (`minced-crispr`)

- **`min_num_repeats` controls the sensitivity-versus-specificity trade-off.** The default of 3 balances both for typical bacterial and archaeal genomes. Lower it to 2 to catch partial or degraded arrays at the cost of more false positives, and raise it to 4 or more when only high-confidence arrays should pass through.
- **The 23 to 47 nt repeat and 26 to 50 nt spacer windows match canonical CRISPR loci.** Widen `max_repeat_length` and `max_spacer_length` to detect atypical families such as Type IV-A or CRISPR systems with unusually long spacers, and lower `min_repeat_length` only when chasing partial repeats since values below 23 nt start to pick up generic tandem repeats.
- **MinCED only locates the array; it does not identify Cas genes or classify the CRISPR system.** Type assignment requires downstream Cas-effector annotation, typically `pyhmmer-hmmsearch` against curated Cas HMMs or a dedicated classifier such as CRISPRcasIdentifier.
- **Inverted length ranges are caught at config time.** Setting `max_repeat_length < min_repeat_length` or `max_spacer_length < min_spacer_length` raises `ValueError` before the run starts, so the call fails fast instead of completing with an empty result set.
- **Spacer count is not an immunity-breadth metric.** Multiple spacers in an array can target the same phage, and many spacers are degraded remnants of historical encounters, so the number of spacers overestimates how many distinct threats the host can recognize today.
