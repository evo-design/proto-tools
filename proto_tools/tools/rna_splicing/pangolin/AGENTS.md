# Pangolin

## Toolkit Notes

These apply to both tools in this toolkit (`pangolin-predict`, `pangolin-score-variants`).

- **GPU recommended.** Pangolin runs on GPU (default `device="gpu"`) for practical throughput. CPU works but is slow, especially for long sequences or many variants.
- **Model weights ship inside the pip package** (~180 MB) and are installed automatically with the standalone environment - no separate weight download or gated access is required.
- **Deterministic outputs.** Pangolin inference is deterministic. The same sequence and tissue selection produce the same scores, so results are cacheable and reproducible.

## Tools

### Pangolin Splice-Site Prediction (`pangolin-predict`)

- **Each sequence needs 5,000 bp of flanking context on each side** (`PANGOLIN_FLANK`). A length-`N` sequence yields predictions for the central `N - 10000` positions, so the minimum input is 10,001 bp. The `output_start` field reports the input index (always `5000`) of the first scored position.
- **`tissues`** selects which of `HEART`, `LIVER`, `BRAIN`, `TESTIS` are ensembled (default: all four). The score columns are emitted in the order given by `tissues`, so request only the tissues you need and read columns by that order.
- Inputs accept a single sequence string (auto-wrapped) or a list; outputs are 1:1 with inputs. Sequences are validated as DNA (A/C/G/T/N, uppercased) before scoring.

### Pangolin Variant Splice Scoring (`pangolin-score-variants`)

- **Variant scoring is sequence-centric: no genome FASTA is required.** Provide each variant's reference window (`sequence`), the 0-based `variant_position`, and the `reference_bases`/`alternate_bases` alleles. The reference allele must match the window at that position, and the variant needs **5,000 bp of flank on each side** (`PANGOLIN_FLANK`).
- **`distance`** (default `50`) sets the ± reporting window around the variant. To report scores over the full window the sequence should provide `PANGOLIN_FLANK + distance` bp of flank on each side; with less context the reporting window is clipped to the available flank.
- **`tissues`** behaves as in prediction: gain and loss are reduced (max increase / max decrease) across the selected tissues. `max_gain`/`max_loss` summary metrics and the `increase_position`/`decrease_position` peaks are reported relative to the variant in bp.
- **Annotation-based score masking (the upstream CLI `--mask` option) is not supported**, because it requires exon annotations; raw gain/loss scores are returned.
