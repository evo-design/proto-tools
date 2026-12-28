# MEME Suite (FIMO)

## Toolkit Notes

These apply to the MEME FIMO tool in this toolkit (`meme-fimo-scan`).

- **Runs on CPU.** FIMO scanning is a CPU operation; `pymemesuite` compiles the MEME Suite C library into its wheel, so there is no GPU acceleration to enable and no separate MEME install or PATH lookup is needed.
- **Motifs are user-supplied.** FIMO ships no motif database; provide your own MEME-format PWM file (e.g. exported from [JASPAR](https://jaspar.elixir.no/)) via `motifs`. Every motif in the file is scanned against every target sequence.
- **Results are returned per input sequence.** `results[i]` holds the matches found in input sequence `i`, positionally aligned to the input. A sequence with no occurrences yields an empty bundle. Scanning is deterministic. Identical inputs return identical matches on repeated calls.

## Tools

### MEME FIMO Motif Scan (`meme-fimo-scan`)

- **`threshold` is the p-value cutoff and is the main sensitivity parameter.** It defaults to `1e-4`, reproducing FIMO's command-line default (`--thresh`). Only matches with a p-value at or below this value are reported. Loosen it (e.g. `1e-3`) to recover weaker sites at the cost of more false positives, or tighten it for stringent calls. The reported q-value gives the false discovery rate for filtering after the scan.
- **`both_strands` controls strand coverage for nucleotide motifs.** It defaults to `True`, scanning the forward strand and its reverse complement (the right choice for DNA/RNA motifs, which can bind on either strand). Set it to `False` for single-strand scans (this maps to FIMO's `--norc`). For protein and other non-complementable motifs the reverse complement is meaningless, so it is ignored automatically and scanning is always forward-only. This matches the FIMO CLI.
- **Motifs come from MEME-format files, such as those exported from JASPAR.** Supply a `.meme` PWM file. Matrices from JASPAR and other databases can be converted to this format. The scan iterates over every motif in the file against every target sequence.
