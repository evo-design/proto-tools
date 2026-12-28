# InterPro

## Toolkit Notes

These apply to every InterProScan tool in this toolkit (`interproscan-fetch`).

- **Requires network access.** The tool calls the live InterPro REST API and iprscan5 service. It does not run offline and keeps no local copy of the data.
- **Sequence submissions are subject to a fair-use concurrency cap.** EBI asks that jobs be submitted in batches of no more than 30 concurrent jobs.

## Tools

### InterProScan Fetch (`interproscan-fetch`)

- **The sequence-submission path requires a contact email.** When `sequence` is provided, `config.email` must be set. Provide it either via the `email` config attribute or via the `INTERPROSCAN_EMAIL` environment variable. An explicit config value overrides the env var. The tool raises a clear `ValueError` before contacting the server if neither is set. The direct accession path ignores `email`.
- **Provide exactly one of `uniprot_id` or `sequence`.** The input validator rejects a call that supplies both or neither.
- **`score` units are not uniform across rows.** The field carries whichever value the source member database publishes, an e-value for some databases and a bit-score for others, so filter by `member_database` before comparing scores.
- **The direct path returns no pathway cross-references.** InterPro's UniProt-keyed endpoint does not surface pathway data, so `pathways` stays empty on that path regardless of configuration. Pathways are only populated on the sequence-submission path.
- **A direct lookup raises when the accession is not indexed.** Very recent or removed UniProt accessions outside InterPro's coverage return no entries, surfacing as a `ValueError` rather than an empty result.
