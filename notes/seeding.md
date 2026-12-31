# Seeding

This note covers how seeds, caching, and dedup interact in proto-tools across deterministic and stochastic tools.

## The two categories

A `@tool()` registration either declares `stochastic=True` or it doesn't. The flag drives three framework behaviors:

1. Skip the cache when `seed is None`.
2. Keep duplicate items in iterable inputs.
3. Cache the whole call rather than individual items.

Dropping the flag does not make a tool cacheable. `cacheable=` is a separate registration argument:
every gradient tool is `cacheable=False` whether or not it is stochastic.

`seed` lives on `BaseConfig`, so every config accepts a `seed` kwarg. Tools that don't actually sample (BLAST, DSSP, etc.) inherit the field but ignore it in their inference, so passing `seed=42` to them is a no-op.

### Deterministic tools (no flag)

Tools whose inference doesn't sample. Some may still call `set_torch_seed(config.seed)` defensively for persistent-worker consistency, but their output is mathematically determined by input + config (modulo GPU float noise). Cache and dedup behave normally, so they are always cacheable and identical iterable items deduplicate.

**Examples by category**

- **Sequence search & alignment**: BLAST, MMseqs2, Foldseek, Foldmason, mafft
- **HMM tools**: hmmsearch, hmmscan, jackhmmer, phmmer, nhmmer
- **Structure analysis & scoring**: DSSP, ipsae, pdockq2, structure-metrics, pyrosetta-energy, pyrosetta-sasa, pyrosetta-sap
- **Single-pass structure prediction**: ESMFold-prediction
- **Forward-pass scoring**: Evo1/2-score, ProGen2/3-score, ESM2/3-score, ProteinMPNN-score, LigandMPNN-score, ESM-IF1-score, FaMPNN-score, FaMPNN-score-all-mutations
- **Predictive models**: Borzoi-prediction, Borzoi-ensemble, Enformer-prediction
- **Annotation & lookup**: InterProScan, Ensembl, AlphaFold-DB lookup, CCD lookup, MinCED, AlphaMissense DB, AlphaGenome
- **Embeddings**: ESMC

### Stochastic tools (`stochastic=True`)

Tools whose algorithm explicitly samples (`torch.multinomial`, `torch.randn`, JAX `random.PRNGKey`, `pyrosetta.rg().set_seed`, etc.). Different seeds produce different outputs.

**Examples by category**

- **Language model samplers**: Evo1-sample, Evo 2-sample, ProGen2-sample, ProGen3-sample, ESM2-sample, ESM3-sample, AbLang-sample
- **Gradient tools**: ProteinMPNN-gradient (random decoding order), AlphaFold2-gradient (MSA subsampling)
- **Inverse folding samplers**: ProteinMPNN-sample, LigandMPNN-sample, ESM-IF1-sample, FaMPNN-sample, FaMPNN-pack
- **Iterative / diffusion structure predictors**: AlphaFold2-binder, AlphaFold3-prediction, Boltz2-prediction, Chai1-prediction, Protenix-prediction
- **Deterministic predictors** (no `stochastic` flag): AlphaFold2-prediction. The seed only varies output when the supplied MSA exceeds `num_msa=512` rows (via cluster subsampling), since single-sequence and shallow-MSA inputs are a pure function of sequence + recycle count.
- **Design tools**: Bindcraft-design, Germinal-design, RFDiffusion3-design
- **Structure dynamics**: BioEmu-sample
- **Monte Carlo scoring**: PyRosetta-relax, PyRosetta-interface-analyzer
- **Random generators**: random-nucleotide-sample, random-protein-sample

## RNG vs hardware non-determinism

Two unrelated sources of variation can make a tool appear "non-deterministic." Only the first is controllable by a seed, and only the first warrants the `stochastic=True` flag.

1. **Algorithmic RNG.** The tool's inference calls `torch.multinomial`, `torch.randn`, JAX `random.PRNGKey`, or any other explicit RNG that meaningfully affects the output. A seed controls this. Tools in this category get `stochastic=True`.
2. **Hardware / numerical noise.** Bit-level variation in floating-point arithmetic from fused GPU kernels (FlashAttention, cuDNN autotune, JAX bfloat16, reduction-order in matmul). The algorithm is mathematically deterministic, but the chip doesn't compute it bit-exact between runs. **No seed controls this.** Deterministic algorithms can reduce this variation at a performance cost and are not enabled globally. `BaseToolOutput.approx_equal` is the contract for this, treating outputs as "equal" up to small float noise.

Reproducibility and diversification tests (`test_seed_reproducibility.py` and `test_seed_diversification.py`) run only against `stochastic=True` tools. Unflagged tools are assumed reproducible by construction, and testing them would amount to testing GPU determinism, which is out of scope.

## Behavior for deterministic tools (no flag)

Seed is accepted but ignored (no-op), and cache and dedup are always on, so behavior is identical regardless of whether `seed` is passed.

### Non-iterable input

```
Input(itemA) + Config() ==> Output(resultA)
```

On a repeat call, the result is the same and the cache hits.

### Iterable input with unique items

```
Input([i1, i2, i3]) + Config() ==> Output([r1, r2, r3])
```

On a repeat call, the result is the same for each input, with per-item cache hits.

### Iterable input with duplicate items

```
Input([i1, i1, i1]) + Config()
  =(Cache dedup: input run only once)=>
  Output([r1, r1, r1])
```

On a repeat call, the result is the same for each input.

### Iterable input with the tool's internal batching

For tools that batch internally (e.g., score tools running model forward passes on chunks of inputs):

```
Input([s1, s1, s2, s3, s4]) + Config()
  =(Cache dedup: only one s1 passed forward)=>
  Tool internal batches: [s1, s2], [s3, s4]
  Tool internal results: [r1, r2], [r3, r4]
  =(Stitch + expand dedup)=>
  Output([r1, r1, r2, r3, r4])
```

There are two distinct layers, because the framework's dedup runs before the tool sees the input, while the tool's internal batching (`batch_size` config) runs over the post-dedup list.

## Behavior for stochastic tools (`stochastic=True`) with `seed=None`

When `seed` is `None`, the cache and dedup are both skipped. Each call draws a fresh random base.

### Non-iterable input

```
Input(itemA) + Config(seed=None) ==> Output(resultX)
```

A repeat call produces a different random result.

### Iterable input with unique items

```
Input([i1, i2, i3]) + Config(seed=None) ==> Output([x1, x2, x3])
```

A repeat call produces different results.

### Iterable input with duplicate items

`Input([i1, i1, i1]) + Config(seed=None)`

↓ *NO CACHE USE for stochastic configs: each position treated as distinct*

Tool sees `[i1, i1, i1]`

↓

`Output([X1, Y1, Z1])`

Each position gets a different result. Repeating the call draws a fresh set of
results because `seed=None` does not request reproducibility.

**Caveat**: this diverse-output behavior depends on the tool's internal RNG advancement (see [Per-item diversification is tool-specific](#per-item-diversification-is-tool-specific) below). For tools whose upstream sampler does not advance RNG per item, identical inputs produce identical outputs even with `seed=None`, and the framework cannot change that.

## Behavior for stochastic tools (`stochastic=True`) with `seed=2`

When `seed` is set, output is reproducible across calls and the whole-call cache
is enabled. Stochastic iterable inputs still keep duplicate items.

### Non-iterable input

```
Input(itemA) + Config(seed=2) ==> Output(resultA)
```

On a repeat call, the result is the same and the cache hits.

### Iterable input with unique items

```
Input([i1, i2, i3]) + Config(seed=2) ==> Output([r1, r2, r3])
```

On a repeat call, the result is the same for each input, with a whole-call cache hit.

### Iterable input with duplicate items

`Input([i1, i1, i1]) + Config(seed=2)`

↓ *NO DEDUP for stochastic iterables*

Tool sees `[i1, i1, i1]`

↓ Tool sets `torch.manual_seed(2)` once

↓ Tool `forward(batch)` → logits

↓ `multinomial(probs[0])` → `r1` *(consumes RNG, advances state)*

↓ `multinomial(probs[1])` → `x1` *(different, advanced state)*

↓ `multinomial(probs[2])` → `y1` *(different again)*

`Output([r1, x1, y1])`

Diverse outputs (per-item RNG advancement) AND reproducible across calls (same seed → same multinomial draw sequence).

The mechanism works as follows. One seed enters the tool, and per-item sampling primitives (`torch.multinomial` or equivalent) consume and advance the global RNG state between batch elements, so identical inputs in the same batch diverge. Same seed → same sequence of multinomial draws → reproducible across calls.

### Iterable input with the tool's internal batching

`Input([s1, s1, s2, s3, s4]) + Config(seed=2)`

↓ *NO DEDUP for stochastic iterables: s1 duplicates passed forward*

Tool internal batches (batch_size=2): `[s1, s1]`, `[s2, s3]`, `[s4]`

↓

Tool internal results: `[r1, x1]`, `[r2, r3]`, `[r4]`

↓

`Output([r1, x1, r2, r3, r4])`

The duplicates in the same internal batch (`[s1, s1]`) diverge because the tool's per-item multinomial advances RNG between them.

## Architectural invariants

The framework follows three rules.

### 1. The seed is set once per execution, not per element

The framework MUST NOT call `set_torch_seed`, derive per-item seeds, or otherwise inject seed manipulation between batch elements. The seed that enters a `stochastic=True` tool's inference is whatever `config.seed` holds (or a fresh random base when `seed is None`), set **once** at the top of the tool's inference.

One execution is not always one call. A batch that exceeds `max_chunk_size` is split across several remote executions, and `ToolPool` partitions a batch across local workers, so what the caller made as one call can become several. Each piece is an independent execution that seeds from scratch, so pieces sharing one seed would put items at matching positions in the same RNG state — exactly the diversity invariant 2 provides.

The framework therefore gives each piece a seed derived from the index of its first item, via `derive_chunk_seed` in `fanout.py`. The piece holding item 0 keeps the caller's seed, so a batch that is never split is unchanged. A tool sees an ordinary `config.seed` and needs no awareness that its batch was split, which keeps the derivation working for a remote device, the local pool, and the MCP surface alike.

**Enforcement:** architectural for the per-element prohibition — `tool_registry.py` contains no unroll/re-seed logic, and re-introducing it should be visible at code-review time. Functional for the derivation: `test_remote_device_pipeline.py` and `test_tool_pool.py` assert that pieces of a seeded batch receive distinct seeds and that a deterministic tool receives one.

### 2. Per-item diversification is the tool's responsibility

Once one seed enters the tool, the tool's existing per-item sampling primitives (`torch.multinomial`, JAX `random.split`, autoregressive decode loops, etc.) consume and advance RNG between items, allowing identical inputs in one batched call to produce different outputs. Many wrapped samplers do not advance RNG per item, and for those the framework cannot make identical inputs diverge (see [Per-item diversification is tool-specific](#per-item-diversification-is-tool-specific)).

**Enforcement:** functional. `test_seed_diversification.py` parameterizes across all `stochastic=True` tools and asserts three pairwise-distinct outputs from three identical inputs.

### 3. GPU batching is preserved

A tool receiving an N-item iterable produces N outputs via the same forward-pass batching it would use for distinct items. The framework does not split an N-item dispatch into N single-item calls, because that would erase the throughput advantage of batched generation and the amortization of fixed per-call overhead (model warmup, KV-cache setup).

**Enforcement:** architectural, same code-path as invariant 1. The diversification test does **not** directly verify that batching is preserved, because a framework that serialized batches would still pass the diversification check and would simply run slower. Code review on changes to `tool_registry.py` and any new dispatch helpers is the catching mechanism.

## Per-item diversification is tool-specific

The "skip dedup, the tool diversifies naturally" behavior above relies on each tool's own sampling code advancing its RNG between items within a batched call. That is a property of the wrapped upstream library, not something proto-tools controls. The framework sets one seed at the top of the tool's inference, and everything after that is internal to the tool, so when an upstream sampler does not advance its RNG per item, identical inputs in one call return identical outputs even with `seed=None`.

This is an inherent consequence of wrapping third-party samplers, not a gap we expect to close. Several stochastic tools do not diversify per item, and there is no general framework-level fix, because the framework cannot reach into an upstream library's sampling loop. Treat per-item diversification and exact reproducibility as best-effort and tool-specific rather than guarantees the framework makes.

### Gradient tools

A gradient tool evaluates a derivative at the state it is given, so identical logits must yield
identical gradients. Only ProteinMPNN (`set_jax_seed`, random decoding order), AlphaFold2
(`af_model.set_seed`, MSA subsampling) and ESMFold2's inversion gradients (a seeded model load)
carry the flag. The masked-PLL gradients mask every scored position in turn and run under
`eval()`, so they draw nothing — the `torch.multinomial` calls in their toolkits belong to the
*sample* tools sharing the same `standalone/inference.py`.

ESMFold's two tools both go unflagged: prediction is a single forward pass, and the gradient path
sends no seed.

## Reproducibility caveats

Keep the following limits in mind.

1. **Ordering matters.** Reproducibility holds for `(inputs in order, config)`. `[i1, i2, i3]` and `[i2, i1, i3]` with the same seed produce different outputs because per-item RNG advancement is sequential.
2. **Bit-exact reproducibility on GPU is not promised.** Float noise from fused kernels, cuDNN autotune, and bfloat16 reductions can cause small variation between runs. `BaseToolOutput.approx_equal` (used by `test_seed_reproducibility.py`) allows for this variation.
3. **How a batch was split is part of the result.** Splitting re-bases each piece's seed, so a stochastic batch run at `max_chunk_size=8` does not match the same batch run whole, or across two local workers rather than four. Matching an unsplit run would mean knowing how many draws each item consumed, which is internal to the tool. Reproducibility holds for a given seed, batch, and split, and the whole-call cache key includes `max_chunk_size` so a stored result is never returned for a size that did not produce it.
4. **Per-item cache is incompatible with skip-dedup for `stochastic=True` tools.** Per-item cache keys are position-independent (`(item, config)`), but for stochastic tools two identical items in one call produce different outputs (per-item RNG advancement), so caching item 0's result as `(i1, seed=2)` and later reusing it at position 1 would be wrong. Stochastic tools therefore use whole-call cache only (key = `(full_input_iterable, config)`), not per-item cache. The realistic call pattern for samplers doesn't exercise partial-batch re-runs, so the loss is minimal.

## Testing

Reproducibility and diversification tests parameterize across **`stochastic=True` tools only**. Unflagged tools are assumed reproducible by construction, and testing them would amount to testing GPU determinism, which is out of scope.

Cross-tool parametrized tests are marked `@pytest.mark.extensive`. They run opt-in via `pytest --with-ext` / `--with-extensive` (not on every PR), and they are not enabled by `--with-slow` or `--only-slow`. This matches the existing pattern for combinatorial tests that fan out across every registered tool.

`tests/seed_tests/test_seed_diversification.py` parameterizes across all `stochastic=True` tools and asserts:

- `[i1, i1, i1] + seed=2` produces three pairwise-distinct outputs (the diversification claim, meaning one distinct result per input position).
- `[i1, i1, i1] + seed=2` is reproducible across calls (per-batch reproducibility, meaning running the same call twice gives the same triple).
- `seed=None` repeat calls produce different results (cache must skip).

`tests/seed_tests/test_seed_reproducibility.py` filters its parametrization to `stochastic=True` tools. Same-seed-same-output is meaningful only there.

`tests/seed_tests/test_stochastic_iterable_routing.py` exercises the framework's cache / dedup / routing using three pure-CPU mock tools in `proto_tools/tools/testing/`:

- `mock-iterable-stochastic`: internal batched sampling
- `mock-iterable-stochastic-serial`: pure serial loop, no batching
- `mock-iterable-deterministic`: deterministic per-prompt scoring

These mocks expose an `items_processed` field so tests can directly observe whether the framework dedup'd before the tool ran, and they run in under a second total and aren't marked `extensive`.
