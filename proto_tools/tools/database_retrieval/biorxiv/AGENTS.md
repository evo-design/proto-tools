# bioRxiv

## Toolkit Notes

- **Requires network access.** Every call is an HTTPS request to the bioRxiv API. No API key is needed.
- **Runs in process on CPU.** There is no environment to build and no worker to start. Runtime is dominated by remote retrieval.

## Tools

### bioRxiv Details (`biorxiv-details`)

- The bioRxiv API has no keyword search. To find preprints by topic, use `europepmc-search` with `SRC:PPR` in the query, then pass the DOI of a hit here.
- DOIs may be bare (`10.1101/2022.12.09.519842`) or a `https://doi.org/` link. Newer bioRxiv and medRxiv DOIs use the `10.64898` prefix.
- The default `server="auto"` tries bioRxiv, then medRxiv. Both servers issue the same DOI prefixes, so the prefix does not identify the server. The result's `server` field names the one that answered. Set `server="biorxiv"` or `server="medrxiv"` to query only that server.
- A DOI that is not found, or that the API rejects, returns a record with `error` set and no metadata. The other DOIs in the call still return.
- Take `published_doi` to `europepmc-search` (`DOI:"..."`) to find the published article and its PMCID.
- Each version's `jats_xml_url` is bioRxiv's full text, including for preprints whose full text Europe PMC does not hold. bioRxiv serves these files behind Cloudflare rate limits, so space out bulk downloads and expect occasional HTTP 429 responses.
- `paperclip-literature-*` also indexes bioRxiv and medRxiv full text, with line-numbered reading, but needs a `PAPERCLIP_API_KEY`.
