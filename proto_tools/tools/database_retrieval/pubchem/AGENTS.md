# PubChem

## Toolkit Notes

These apply to every PubChem tool in this toolkit (`pubchem-fetch`).

- **Requires network access.** The tool calls the live PubChem PUG REST API. It does not run offline and keeps no local copy of the database.
- **Subject to PUG REST throttling.** PubChem applies dynamic per-user throttling, with limits of no more than 5 requests per second, 400 requests per minute, and 300 seconds of running time per minute. Exceeding them returns HTTP 503.

## Tools

### PubChem Fetch (`pubchem-fetch`)

- **Ambiguous names resolve to multiple CIDs.** A generic name can match many compounds. The tool deterministically selects the first CID and records the full list in `all_matched_cids`. Pass a CID directly when the identity must be exact.
- **Prefer CID inputs for large batches.** Supplying a CID skips the resolution call and reduces the request count per query, which matters under the rate limits.
- **Synonym, description, and BioAssay retrieval each add a request.** Enabling them issues an extra HTTP call, and for common compounds the BioAssay list can return thousands of identifiers.
- **Results track the live database.** The same call can return updated structures or properties as PubChem ingests new depositions. It is not pinned to a release.
