# Random Protein Sampling

## Toolkit Notes

These apply to every Random Protein Sampling tool in this toolkit (`random-protein-sample`).

- **Runs on CPU.** The sampler is pure Python with no model and no external dependencies. Execution is near-instant.
- **Deterministic only with a seed.** Without a `seed` the filled positions differ every run. Set one when you need reproducible libraries.

## Tools

### Random Protein Sampling (`random-protein-sample`)

- **`codon_scheme` (default `UNIFORM`) sets the amino-acid distribution.** `UNIFORM` draws all twenty amino acids equally; degenerate schemes (`NNK`, `NNS`, `NDT`, `DBK`, `NRT`) weight each amino acid by how many of the scheme's codons encode it, so residues such as leucine, serine, and arginine appear more often than methionine or tryptophan.
- **`NDT` gives an even 12-amino-acid library.** It encodes twelve amino acids with no codon redundancy, so each is equally likely; useful for small focused libraries.
- **Stop codons are excluded by default.** Set `allow_stop_codons` to `True` to include the stop symbol `*` in the distribution: for degenerate schemes it is weighted by its stop-codon count, and for `UNIFORM` it is an equally weighted 21st symbol.
- **`excluded_amino_acids` removes residues from sampling.** For example, set `["C"]` to avoid cysteine or `["C", "A"]` to remove cysteine and alanine from every masked position. An empty list is treated like `None`; excluding every residue reachable by the selected `codon_scheme` raises an error.
- **`_` masks override the masking strategy.** If an input already contains `_`, exactly those positions are filled and `masking_strategy` is ignored; remove the `_` characters to let the strategy choose positions instead.
- **`masking_strategy.fixed_positions` are 1-indexed.** Positions listed there are never mutated; they are specified using 1-based indexing to match biological residue selection conventions.
- **Set `seed` for reproducibility.** Sampling is otherwise nondeterministic; a fixed seed makes the filled sequences reproducible across runs.
