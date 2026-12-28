# Paperclip

## Toolkit Notes

These notes apply to all four Paperclip tools.

- **For interactive or agentic work, use the Paperclip MCP server.** See the [Paperclip install guide](https://paperclip.gxl.ai/install) to connect it to your agent. These tools are for calling Paperclip from Python programs.
- **Requires authenticated network access.** No literature database is bundled or synchronized locally; every call is an HTTPS request to the Paperclip service.
- **Runs in process on CPU.** There is no environment to build and no worker to start; runtime is dominated by remote retrieval.

## Tools

### Paperclip Literature Search (`paperclip-literature-search`)

- For general biomedical literature, search `pmc`, the default. Use `papers` to cover PMC, bioRxiv, medRxiv, and arXiv together.
- Narrow results with `year`, `journal`, `author`, or `article_type` rather than adding those words to the query.
- Set `include_abstracts=False` for a compact hit list to triage, then read the promising papers with `paperclip-literature-document`.
- Up to 100 hits, a smaller `limit` returns a prefix of a larger one, as long as the Paperclip index has not been updated in between.

### Paperclip Literature Lookup (`paperclip-literature-lookup`)

- Pass the returned `document_id` to `paperclip-literature-document` to read the paper.

### Paperclip Literature Grep (`paperclip-literature-grep`)

- Corpus-wide grep is time-bounded, so repeated calls can return a different set or order of matches.
- If a rare pattern returns nothing, retry with `exhaustive=True` to give the scan more time.

### Paperclip Literature Document (`paperclip-literature-document`)

- `document_id` takes a Paperclip id (`PMC11754230`, `bio_29a07e4e799b`, `arx_2605.11347`) or one as copied: lowercase `pmc...`, a PMC or Paperclip article link, or an arXiv id or link. Find a paper by DOI or PMID with `paperclip-literature-lookup` first.
- The paper's citation details come back typed in `document.paper`, the same fields a search hit carries.
- Prefer `read="lines"` (the default, first 100 lines) or `read="grep"` with a `pattern`. `max_matches` (20 by default) caps how many matching lines a grep returns. GXL advises against reading whole papers.
- `read="full_text"` returns the complete paper as `content`, which can be long.
- Set `PAPERCLIP_API_KEY` before retrieval, or `PAPERCLIP_TOKEN` for a bearer token. The config fields `paperclip_api_key` and `paperclip_token` take precedence. The tools do not read credentials saved by an interactive `paperclip login`.
- Without a key, `europepmc-search` and `europepmc-fulltext` search and read open-access PMC articles and preprints through Europe PMC's public API, without line numbers.
- `PAPERCLIP_BASE_URL` points the tools at a different Paperclip deployment.
- Treat literature as evidence for candidate generation, not functional validation.
