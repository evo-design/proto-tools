# Random Nucleotide Sampling

## Toolkit Notes

These apply to every Random Nucleotide Sampling tool in this toolkit (`random-nucleotide-sample`).

- **Runs on CPU.** The sampler is pure Python with no model and no external dependencies. Execution is near-instant.
- **Deterministic only with a seed.** Without a `seed` the filled positions differ every run. Set one when you need reproducible libraries.

## Tools

### Random Nucleotide Sampling (`random-nucleotide-sample`)

- **`substitution_scheme` (default `N`) sets the substitution alphabet.** `N` allows any base for maximum diversity; restrict it to bias the library, for example `R` for purines (A/G), `S` for strong pairs (G/C), or `W` for weak pairs (A/T).
- **`_` masks override the masking strategy.** If an input already contains `_`, exactly those positions are filled and `masking_strategy` is ignored; remove the `_` characters to let the strategy choose positions instead.
- **`sequence_type` (default `auto`) controls RNA handling.** `auto` treats the sequence as RNA only when it contains `U`; force it with `dna` or `rna`. In RNA mode sampled `T` bases are written as `U`, so set `rna` explicitly when the input is fully masked.
- **`masking_strategy.fixed_positions` are 1-indexed.** Positions listed there are never mutated; they are specified using 1-based indexing to match biological residue selection conventions.
- **Set `seed` for reproducibility.** Sampling is otherwise nondeterministic; a fixed seed makes the filled sequences reproducible across runs.
