# arXiv

## Toolkit Notes

- **Requires network access.** Every call is an HTTPS request to the arXiv API. No API key is needed.
- **Runs in process on CPU.** There is no environment to build and no worker to start. Runtime is dominated by remote retrieval.

## Tools

### arXiv Search (`arxiv-search`)

- Queries use arXiv field prefixes: `ti:` (title), `au:` (author), `abs:` (abstract), `cat:` (category), and `all:`. Combine them with `AND`, `OR`, and `ANDNOT`, and quote phrases, as in `ti:"protein binder" AND cat:q-bio.BM`.
- A bare word without a prefix searches all fields, which can match loosely. Prefer `ti:` or `abs:` with a phrase.
- Set `sort_by="submittedDate"` for the newest preprints first.
- arXiv asks for at most one request every three seconds over a single connection. The limit applies across all calls in the process, retries included, so concurrent calls queue behind each other and each query waits its turn.
- A query arXiv rejects, such as one with malformed syntax, returns a result with `error` set and no hits, and the other queries still run.
- `doi` and `journal_ref` are filled only when authors add them after publication.
- `paperclip-literature-search` with `sources=["papers"]` also covers arXiv, with full text and line-numbered reading, but needs a `PAPERCLIP_API_KEY`. This tool needs no key and returns arXiv metadata and abstracts only.
