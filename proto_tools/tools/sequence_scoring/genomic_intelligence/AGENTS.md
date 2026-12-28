# Genomic Intelligence

## Toolkit Notes

These apply to every tool in this toolkit (`gi-promoter`, `gi-splice`, `gi-enhancer`, `gi-chromatin`, `gi-annotation`, `gi-expression`, `gi-find-genes-and-predict-expression`).

- **Requires network access and an API key.** Every tool calls the hosted Genomic Intelligence API. None runs offline, and no weights are downloaded. Set `GI_API_KEY`, or pass `gi_api_key` in the config; request a key at [genomicintelligence.ai](https://genomicintelligence.ai). The key is excluded from the cache key, so rotating it does not invalidate cached results.
- **No GPU is used.** Inference runs on the vendor's hardware, so these are CPU-local clients regardless of what is available on the host.
- **Every tool takes a list and returns one result per input, in order.** That is the shape a Constraint or Optimizer consumes when scoring a population. A bare DNA string is accepted in place of a list.
- **Length bounds are checked locally before any request.** Each task's floor comes from its own published request schema; every task caps at 500,000 bp.
- **Leave `model` unset.** The service resolves the current default per task, and pinning an identifier means a retired model fails hard. Enumerate the alternatives with `GET /v1/tasks/{task}/models`.
- **Errors carry a machine-readable code from a closed enum** plus a `request_id` for support. Branch on the code rather than the HTTP status.
- **A malformed 2xx is refused, not coerced.** A response that is well-formed HTTP but contradicts the published shape raises rather than parsing to zeros: a body that is not a `{data, meta}` envelope, or whose `data` is missing or empty, raises `GIAPIError` carrying the status and `request_id`; a field inside `data` that is documented as an object or an array and arrives as something else raises `GIResponseShapeError` naming that field. Absent and null members stay legitimate, since a task with nothing to report omits them.

## Tools

### GI Promoter (`gi-promoter`)

- **Minimum input is 300 bp.** This is a task floor published on the endpoint's request schema, so selecting a different `model` does not lower it.
- **Windows shorter than the model's context are padded.** A short sequence still scores, but the model sees padding; compare against the model's context window when interpreting a marginal call.
- **`threshold` is applied server-side.** Lowering it returns more regions without re-running inference.

### GI Splice Sites (`gi-splice`)

- **Submit transcript orientation.** The model is strand-specific, and the wrong strand does not fail loudly: it returns sites at different positions, frequently at high confidence. No score or count identifies a mis-oriented submission after the fact, so reverse-complement minus-strand genes before calling.
- **A site's `start`/`end` is a token span, not the junction base.** It bounds one variable-width tokenizer token (4–10 bp across the sequences measured so far), and the exon/intron boundary lies somewhere inside it. Locate a boundary to within the span; do not reduce the pair to a single base position, and do not intersect it against reference annotation as though it were one.
- **Minimum input is 100 bp.**
- **Very low thresholds return every scored position.** The response grows accordingly; the default is a working value.

### GI Enhancer Activity (`gi-enhancer`)

- **Minimum input is 50 bp**, the lowest floor in the toolkit.
- **The developmental/housekeeping split is a *Drosophila* assay definition.** Read the two scores as relative activity within a comparison rather than as calibrated cross-species values.
- **The endpoint declares no task-specific options.** Only the shared configuration applies.

### GI Chromatin State (`gi-chromatin`)

- **Minimum input is 200 bp.**
- **The panel is large.** Lowering `threshold` materially increases the size of the response the service returns.
- **Calls span many cell types and assays.** The tool reports totals and per-category counts rather than the individual calls, so a high count is not evidence about any one cellular context.

### GI Gene Annotation (`gi-annotation`)

- **Minimum input is 1,000 bp**, the highest floor apart from expression.
- **Detection is strand-insensitive.** Genes on either strand are found from a single submission, and the reported `strand` is relative to the sequence as submitted.
- **This is the slowest task.** Setting `respond_async` returns a job id and polls it, which avoids holding a long request open. That is a latency preference, not a requirement.

### GI Gene Expression (`gi-expression`)

- **Give it enough flank.** Submit at least 9,198 bp with the TSS at least 4,599 bp from each end, plus `tss_index` unless the sequence is exactly 9,198 bp. That is the floor, not a target: longer-window models read much further. Read `GET /v1/tasks/expression/models` (public, no key) and take F, the largest `bio_spec.recommended_flank_bp` among the listed models, with 2F within `request_max_bp`. Submit 2F bp in transcript orientation with the TSS at offset F (0-based: plus strand `[tss - F, tss + F)`, minus strand `(tss - F, tss + F]` reverse-complemented) and set `tss_index` to F. One such sequence serves every listed model, so a new default needs no change. A TSS too close to either end is rejected rather than padded.
- **`description` is conditioning text, not a label.** It is fed to the model, so rewording it changes the prediction. Hold it fixed across runs you intend to compare.
- **An in-range but wrong `tss_index` still scores.** It simply scores a different window, so the tool reads the applied window back from the response as `scored_window` rather than assuming it. Its width depends on the model.
- **The sequence is never reverse-complemented.** Submit minus-strand genes in transcript orientation.

### GI Find Genes and Predict Expression (`gi-find-genes-and-predict-expression`)

- **Minimum input is 1,000 bp**, and the ceiling is the endpoint's own 500,000 bp, which is not the expression model's window.
- **This is the only endpoint with a delivery rule.** A synchronous request above 50,000 bp is refused. The tool switches to polling automatically.
- **Each gene's window takes as much flank as the expression model can use**, limited by what the submitted sequence holds, so a longer region around the genes scores better. Near a boundary the window is padded with `N` on the short side. A gene whose window would be more than half padding is skipped, with the reason reported.
- **JSON only.** Unlike the predict endpoints, it declares no text output format.
