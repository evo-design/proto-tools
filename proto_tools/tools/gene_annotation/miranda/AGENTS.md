# miRanda

## Toolkit Notes

These apply to every miRanda tool in this toolkit (`miranda-scan`).

- **microRNA queries are user-supplied.** miRanda does not ship a microRNA database; obtain query sequences from [miRBase](https://www.mirbase.org/) (or your own designs) and pass them as `mirna_queries`.
- **Target sequences should be mRNAs or 3'UTRs, not whole genomes.** The aligner builds a query-by-target dynamic-programming matrix, so memory scales with target length. Scan transcript-scale sequences, and use `trim` to cap very long targets rather than feeding whole chromosomes.
- **Statistical shuffling and Z-scores are not supported.** The randomization-based Z-score significance machinery is non-functional upstream and is not exposed by the wrapper. Rank candidates by score and free energy instead.

## Tools

### miRanda Target Scan (`miranda-scan`)

- **`score_threshold` and `energy_threshold` set the sensitivity-versus-specificity trade-off.** Lowering **score_threshold** below the default of 50 and raising **energy_threshold** toward 0 from the default of -20 kcal/mol both admit weaker sites and recover more candidates at the cost of more false positives. Tighten them in the other direction for high-confidence calls.
- **Enable `strict` for higher confidence.** **strict** defaults to off. Turning it on passes `-strict` for stringent miRNA:target 5'-seed duplex heuristics that drop noisier, lower-confidence hits.
- **Disable `compute_energy` for a much faster score-only scan.** **compute_energy** runs the ViennaRNA free-energy phase by default. Turning it off skips that phase entirely (the reported energy is then 0.0), which is useful for quick large-scale complementarity sweeps where ΔG ranking is not yet needed.
- **All reported positions are 1-indexed and inclusive** on both the target and the microRNA, matching biological coordinate conventions.
