# Primer3

## Toolkit Notes

These apply to the Primer3 tool in this toolkit (`primer3-thermodynamics`).

- **Runs on CPU, no model weights.** primer3-py compiles the Primer3 C library into its wheel, so a single `pip install` provides everything; there is no GPU path and nothing to download at first use.
- **Inputs are strictly A/C/G/T.** Sequences are uppercased and validated; degenerate bases (`N`, IUPAC ambiguity codes) are rejected because the nearest-neighbor model needs concrete bases.
- **Scoring is per-oligo and batchable.** Pass a list of oligos to score them in one call; results are returned in input order. Bundle a `partner` with an oligo to compute its heterodimer ΔG.

## Tools

### Primer3 Thermodynamics (`primer3-thermodynamics`)

- **For qPCR, aim for Tm 58–62 °C, GC 40–60%, and a GC clamp.** Keep the two primers of a pair within ~1 °C of each other. `gc_clamp=True` (a G or C in the last two 3' bases) helps 3' anchoring, but avoid more than three G/C in the last five bases to prevent mispriming.
- **Treat ΔG thresholds as guidelines: hairpin > −2 kcal/mol, homodimer and heterodimer > −6 kcal/mol.** More negative values indicate stable competing structures. Because ΔG depends on temperature, set `temp_c` to your annealing temperature (default 37 °C) for the most relevant hairpin/dimer numbers.
- **Defaults match primer3-py, not a qPCR preset.** `dv_conc=1.5`, `dntp_conc=0.6`, and `dna_conc=50` reproduce Primer3 directly. Typical qPCR conditions are closer to `dv_conc≈3`, `dntp_conc≈0.8`, `dna_conc≈200–250`; set them explicitly to match your master mix, since they shift Tm and every ΔG.
