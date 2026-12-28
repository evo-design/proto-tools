# AlphaFold DB

## Toolkit Notes

These apply to every AlphaFold DB tool in this toolkit (`alphafold-db-fetch`).

- **Requires network access.** The tool calls the live AlphaFold DB REST API. It does not run offline and keeps no local copy of the database.
- **Subject to AlphaFold DB rate limits.** The EMBL-EBI API is unauthenticated and applies per-IP fair-use limits ([EMBL-EBI Terms of Use](https://www.ebi.ac.uk/about/terms-of-use/)). Space out high-volume requests.

## Tools

### AlphaFold DB Fetch (`alphafold-db-fetch`)

- **Coverage is broad but not universal.** When AFDB has no prediction for an accession the tool raises `ValueError`. Catch that error and fall back to predicting the structure from sequence.
- **A high `mean_plddt` can hide locally unreliable regions.** Inspect the per-residue pLDDT on `structure.metrics` before trusting any specific residue.
- **`latest_version` advances when AFDB refreshes a prediction.** Cache it alongside any structure you persist and refetch when it moves past the cached value.
- **Multiple records signal isoforms or fragments.** The canonical record is selected by default and a warning lists the alternatives. To select a non-canonical isoform, pass the `isoform` input, and check `entry_id`, `sequence_start`, and `sequence_end` to confirm which record was returned.
- **Low-confidence regions are usually real disorder, not a prediction error.** Disordered or flexibly linked regions get very low per-residue confidence (pLDDT) and high predicted aligned error (pAE) between regions because they have no single fixed shape. Find those residue ranges from the per-residue pLDDT array and trim or down-weight just those residues. Do not throw away the whole prediction, because the confident domains are still reliable.
