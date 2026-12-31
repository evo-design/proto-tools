# IgLM

## Toolkit Notes

The Proto guides for tool persistence, device management, parallel execution, and cloud inference apply to all three IgLM tools.

- **Model checkpoints:** Two pretrained checkpoints are available: `IgLM` (13M parameters) and `IgLM-S` (1.4M parameters). Both support the same conditioning vocabulary. The larger model is used for the principal evaluations in the original publication.
- **Model weights:** Both checkpoints are distributed with the upstream Python package, so no separate model download or authentication is required.
- **Licensing:** IgLM is distributed under the JHU Academic Software License Agreement. Use is restricted to eligible non-commercial, non-profit purposes unless a separate commercial license is obtained.
- **Supported sequences:** IgLM was trained on antibody heavy- and light-chain variable domains. Constant regions, linked antibody constructs, and unrelated proteins fall outside its intended training distribution.
- **Conditioning:** The model supports two chain types and six species of origin. These categories are fixed by the pretrained vocabulary and cannot be extended through inference settings alone.
- **Batch processing:** `batch_size` controls the number of sequences processed together. Larger batches can improve generation throughput, subject to available device memory.
- **Sampling:** Generation is stochastic, and multiple candidates can be produced for each input. Sampling temperature and nucleus probability provide control over sequence diversity.
- **Output organization:** Generated sequences are grouped by input, preserving the association between each prompt or parent antibody and its candidate designs.
- **Evaluation:** IgLM likelihood provides a measure of sequence plausibility under its training distribution, not a calibrated estimate of antibody function or developability. Additional computational and experimental evaluation is recommended.

## Tools

### IgLM Sequence Generation (`iglm-sample`)

- **Chain and species conditioning:** `chains` accepts `heavy` or `light`, while `species` supports `human`, `mouse`, `rat`, `rabbit`, `rhesus`, and `camel`. A single value can be applied to an entire batch, or separate values can be provided for individual sequences.
- **Sequence diversity:** `temperature` and `top_p` control sampling diversity. Lower values favor more probable residues, while higher values allow a broader range of sequences. The paper explores temperatures of 0.8-1.2.
- **Number of sequences:** `num_sequences_per_input` specifies the number of distinct sequences requested for each input. If the implementation cannot generate enough unique, valid sequences within its sampling budget, it raises an error rather than returning an incomplete collection.
- **Maximum length:** `max_length` sets the total token budget, including conditioning tokens and the input prompt. The default is 150, and both released models support a context length of up to 512 tokens. Sequences that fail to terminate within the available budget are discarded.
- **Prompt handling:** By default, `prepend_prompt=True` includes the original prompt in the returned sequence. Set it to `False` to return only the generated continuation.

### IgLM Span Redesign (`iglm-infill`)

- **Span coordinates:** Residue positions are 1-indexed and inclusive. For example, `IgLMSpan(start=99, end=106)` selects eight residues. The implementation converts these coordinates to the 0-indexed, end-exclusive format used by upstream IgLM.
- **Variable-length generation:** IgLM determines the length of each replacement span, which may differ from the original. The generated residues are available through `infilled_residues`, and their updated positions are recorded in `spans`.
- **Scoring generated regions:** The returned `spans` can be passed directly to `iglm-score` to calculate the conditional likelihood of each redesigned region without manually adjusting coordinates.
- **Span length:** The model was trained with masked regions of 10-20 residues. It can generate replacements of other lengths, but performance outside the training distribution is less well characterized.
- **Maximum length:** `max_length` must accommodate the masked parent sequence, its conditioning tokens, and the generated replacement. Increase the default of 150 when working with longer sequences or expecting longer replacements.

### IgLM Scoring (`iglm-score`)

- **Span coordinates:** Spans use the same 1-indexed, inclusive convention as `iglm-infill`. Returned infilling spans can be supplied directly to the scoring tool.
- **Whole-sequence and conditional scoring:** Omit `spans` to evaluate complete sequences. Providing a span scores that region using the remaining sequence as context.
- **Comparing scores:** `log_likelihood` is summed over the scored tokens and depends on sequence length. Use `avg_log_likelihood` or `perplexity` when comparing sequences of different lengths. Lower perplexity indicates greater likelihood under the model.
- **Conditioning consistency:** Compare scores obtained using the same checkpoint, chain type, species, and scoring procedure. Scores from different conditioning settings should not be treated as directly equivalent.
- **Scoring convention:** Following the upstream implementation, likelihood calculations include the terminal token. `avg_log_likelihood` is the mean per-token log-likelihood, and `perplexity` is calculated as `exp(-avg_log_likelihood)`.
- **Per-position logits:** Set `return_logits=True` to obtain token logits for each scored position. These are returned with the vocabulary needed to identify the corresponding amino acid and special tokens.
