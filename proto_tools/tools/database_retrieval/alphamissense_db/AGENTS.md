# AlphaMissense DB

## Toolkit Notes

These apply to every AlphaMissense DB tool in this toolkit (`alphamissense-db-fetch`).

- **Requires network access.** The tool downloads the AlphaMissense CSV from the AlphaFold Protein Structure Database. It does not run offline and keeps no local copy of the predictions.
- **Subject to EMBL-EBI fair use.** The CSV is an anonymous static download from AlphaFold DB with no API key or account. Observe the [EMBL-EBI terms of use](https://www.ebi.ac.uk/about/terms-of-use/) and space out high-volume requests.

## Tools

### AlphaMissense DB Fetch (`alphamissense-db-fetch`)

- **The tool always returns the entire prediction set.** There is no server-side filtering on the static CSV. Filter the returned `predictions` list in your own code by position, score, or classification.
- **Cache the output once per accession.** A typical protein has roughly 7,000 to 20,000 substitution rows. Fetch once and reuse the result rather than refetching inside tight loops.
- **Group by `position` for hotspot analysis.** `mean_pathogenicity` over a wide region is a coarse summary. Inspect predictions grouped by residue position to surface hotspots.
- **Coverage is human canonical isoforms only.** Non-canonical isoforms and non-human accessions return a 404 and surface as a clear error. Resolve the accession with the UniProt tool first if the organism is uncertain.
