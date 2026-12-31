# PyHMMER

## Toolkit Notes

These apply to every PyHMMER tool in this toolkit (`pyhmmer-hmmsearch`, `pyhmmer-hmmscan`, `pyhmmer-phmmer`, `pyhmmer-nhmmer`, `pyhmmer-jackhmmer`).

- **Runs on CPU with SIMD acceleration.** The HMMER3 filter cascade is SIMD-vectorised on x86 platforms. pyhmmer compiles HMMER from source at install time and inherits whatever instruction sets the build host exposes, with no GPU acceleration to enable.
- **Self-contained after install.** The HMMER C library is compiled into the PyHMMER wheel, so no separate HMMER install or PATH lookup is needed. HMM databases such as Pfam-A still have to be downloaded separately.
- **`num_threads` parallelises within a single search.** Default `0` auto-detects the available cores. Memory scales with HMM database size. Pfam-A (around 20,000 HMMs) needs roughly 2 GB of RAM held resident.
- **Reporting versus inclusion thresholds are independent filters.** `evalue_threshold` / `score_threshold` (and their `domain_*` siblings) control what appears in the output, while `inclusion_evalue_threshold` marks the stricter "trusted" subset via the `included` and `domain_included` flags. `jackhmmer` seeds the next iteration's HMM from the included set, so the inclusion threshold drives iterative behaviour while reporting only affects what is returned.

## Tools

### PyHMMER Profile Search (`pyhmmer-hmmsearch`)

- **`bit_cutoffs="gathering"` activates the Pfam-curated thresholds and replaces the E-value filter.** Each Pfam HMM ships a hand-curated gathering (`--cut_ga`) cutoff that defines family membership, together with the auto-derived noise (`--cut_nc`) and trusted (`--cut_tc`) cutoffs that bracket the curated set. Use `"gathering"` for routine Pfam annotation. Ad-hoc HMMs without stored cutoffs raise `MissingCutoffs`.
- **The default `evalue_threshold=10.0` is intentionally permissive.** Tighten to `0.001` for confident annotation or `1e-10` for stringent homology detection. Loose thresholds are useful only when you plan to post-filter on `included` or `domain_included`.

### PyHMMER HMM Scan (`pyhmmer-hmmscan`)

- **Pick `hmmscan` versus `hmmsearch` by what you are querying with.** `hmmscan` takes sequences as queries and a database of HMMs as the target. `hmmsearch` is the reverse. For one or a few queries against Pfam, `hmmscan` is the natural choice. For one HMM against a large sequence database, `hmmsearch` is much faster.
- **`bit_cutoffs="gathering"` applies here too and is the recommended Pfam annotation default.** As with `hmmsearch`, the cutoff is read from the HMM file and ad-hoc HMMs without stored cutoffs will fail with `MissingCutoffs`.

### PyHMMER Single-Sequence Protein Search (`pyhmmer-phmmer`)

- **A single-query, single-target search will not converge.** `phmmer` builds the HMM from the query against the target database's residue statistics. A database of one sequence has no background to estimate against. Use `phmmer` with a real target proteome, not a synthetic pair.

### PyHMMER Nucleotide Search (`pyhmmer-nhmmer`)

- **`strand` defaults to `"both"` and searches the forward and reverse-complement strands.** Set `"watson"` to restrict to forward or `"crick"` to restrict to reverse-complement when the orientation of a hit is meaningful (e.g., on annotated coding strands).

### PyHMMER Iterative Protein Search (`pyhmmer-jackhmmer`)

- **`inclusion_evalue_threshold` is the lever that controls iterative drift.** Each iteration rebuilds the HMM from hits that pass the inclusion thresholds (`--incE` / `--incdomE`, defaults `0.01`). A looser inclusion threshold pulls in more sequences per round and increases the risk of pulling in unrelated families. Tighten it when iterations start drifting.
- **`max_iterations` defaults to 5 and the search exits early on convergence.** Raising it rarely helps if the search has already converged on a stable set, and a higher cap multiplies runtime on long-running jobs.
