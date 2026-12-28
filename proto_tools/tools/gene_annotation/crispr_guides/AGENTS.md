# CRISPR Guide Enumeration

## Toolkit Notes

These notes apply to every tool in the CRISPR Guide Enumeration toolkit.

- **Pure CPU operation.** Enumeration runs in process with no separate environment, model weights, network access, or local database.
- **Naturally batched.** One call accepts multiple independently identified intervals and returns exactly one candidate bundle per interval.
- **Deterministic.** Identical normalized sequence and configuration inputs produce identical ordered candidates.

## Tools

### CRISPR Guide Enumeration (`crispr-guides-enumerate`)

- **Supply intervals in reference plus-strand orientation.** Set each region's 1-indexed `start`. The tool derives all plus- and minus-strand coordinates from that representation.
- **Write the PAM in nuclease orientation.** Use `pam_side="three_prime"` for patterns such as SpCas9 `NGG`, or `pam_side="five_prime"` for patterns such as Cas12a `TTTV`.
- **`pam_strand` is the strand carrying the protospacer and PAM.** The guide RNA matches the protospacer and pairs with the opposite strand.
- **Fetch enough exterior sequence.** A candidate near an interval edge keeps whatever flank is available, so its `context_sequence` is shorter than `context_5p + protospacer + PAM + context_3p`.
- **Chain the output.** Under the defaults, `context_sequence` is the 30-nt window Rule Set 3 scores (4-nt flank, 20-nt protospacer, 3-nt PAM, 3-nt flank), and `protospacer` is what a mismatch-aware off-target search takes.
- **Score downstream.** This tool intentionally performs no guide ranking, efficacy prediction, off-target search, or candidate selection.
