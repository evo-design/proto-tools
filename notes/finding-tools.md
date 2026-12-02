# Finding Tools

This note covers how to discover, inspect, and call every registered tool through `ToolRegistry` and the `proto-tools` CLI, including discovery, prose documentation, Pydantic schemas, example inputs, citations, links, license and access metadata, and run functions. The same API supports in-process Python callers, scripts, notebooks, MCP/wire consumers, and the `proto-tools` CLI.

## Python Entry Point

```python
from proto_tools.tools.tool_registry import ToolRegistry
```

Returned values are Pydantic v2 `BaseModel` instances or plain JSON-serializable types. Outputs should round-trip through `.model_dump()` or `.model_dump_json()`.

## CLI and MCP

The CLI verbs `list`, `search`, `schema`, `example`, `info`, `run` and `workspace` mirror the MCP tools `list_tools`, `search_tools`, `get_tool_schema`, `get_tool_example`, `get_tool_info`, `run_tool` and `workspace_info`. The CLI, the local MCP server, and the hosted MCP server all call the same functions in `proto_tools/mcp/tools.py`, so they return the same results.

```bash
proto-tools search "predict a protein structure"
proto-tools list --category masked_models
proto-tools schema esm2-embedding
proto-tools example esm2-embedding --as-python
proto-tools info esm3-embedding              # links, citation, DOI, license, weights access
proto-tools run esm2-embedding --example
proto-tools run esm2-embedding --inputs @inputs.json --config '{"model_checkpoint": "esm2_t6_8M_UR50D"}'
proto-tools workspace --device modal
```

These commands report on this machine unless given `--device modal`. `list`
and `search` print text unless given `--json`. The other commands print the MCP
payload as JSON and exit with code 1 when it reports `"ok": false`. An unknown
key also returns `did_you_mean` suggestions.

`python -m proto_tools` is equivalent when the `proto-tools` executable is shadowed.

### CLI Only

These developer docs views have no MCP counterpart.

```bash
proto-tools catalog --json
proto-tools docs esm2-embedding
proto-tools docs esm2-embedding --json
proto-tools input esm2-embedding
proto-tools signature esm2-embedding
proto-tools notebook esm2-embedding
```

## Identifier Resolution

Most registry APIs accept multiple identifier forms.

| Form | Example | Toolkit-level APIs | Per-tool APIs |
|---|---|---|---|
| Registry key | `"esm2-embedding"` | yes | yes |
| Run-function name with `run_` | `"run_esm2_embeddings"` | yes | yes |
| Run-function name without `run_` | `"esm2_embeddings"` | yes | yes |
| Docs path | `"masked-models/esm2"` | yes | yes if single-tool toolkit |
| Toolkit directory name | `"esm2"` | yes | raises if ambiguous |

Toolkit-level README APIs resolve to the toolkit directory, while per-tool APIs must identify one registered operation. A multi-tool toolkit name raises `ValueError` with the valid tool keys.

## Discovery

```python
ToolRegistry.list_all()
ToolRegistry.count()
ToolRegistry.list_categories()
ToolRegistry.list_by_category("masked_models")
ToolRegistry.catalog()
ToolRegistry.list_gpu_tools()
ToolRegistry.list_cpu_tools()
ToolRegistry.list_in_process_tools()
```

`ToolRegistry.list_all()` and related list methods return `ToolSpec` objects, not string keys. To test membership or build a set of tool names, use `{spec.key for spec in ToolRegistry.list_all()}`, and do not call `set(ToolRegistry.list_all())`, because `ToolSpec` objects are Pydantic models and are not hashable.

Each `ToolSpec` carries structured metadata including registry key, label, category, description, device requirements, Pydantic input/config/output model classes, run function, iterable fields, cache behavior, and source path. `spec.in_process` is true when the tool runs in the main process: it uses no GPU and has no `standalone/` environment, or it is registered with `in_process=True` because its toolkit's environment belongs to a sibling tool (see `tool-environments.md`). It is never true for a GPU tool, because GPU placement is enforced at the boundary where a call is dispatched to a worker: `ToolInstance.dispatch` takes a `DeviceManager` allocation or lease for the GPU, then starts the worker subprocess with `CUDA_VISIBLE_DEVICES` pinned to it. A tool running in the main process never crosses that boundary, so nothing would allocate, pin, or evict its GPU. A call to an in_process tool that names a remote device runs in the main process unless a deployment exists to fan a large batch out. `spec.has_deployment` is true when a remote deployment is written for the tool in `proto_tools.modal.tool_map.TOOL_MAP`; it does not say whether that deployment is live in a given workspace. `spec.local_only` is the reason a tool may never run remotely, or `None`. `spec.toolkit_dir` is the directory of the defining file. `spec.is_external` is true when that file is outside `proto_tools/tools/` (a downstream package, a test file, or a notebook). External tools are registered when their module is imported, so they appear in `list_all()` only after that import. See `external-toolkits.md`.

## Documentation Extraction

Prefer structured doc APIs over ad hoc README parsing.

```python
ToolRegistry.get_readme("esm2-embedding")
ToolRegistry.get_readme_section("esm2-embedding", "Background")
ToolRegistry.get_readme_sections("esm2-embedding")
ToolRegistry.get_tool_docs("esm2-embedding")
ToolRegistry.get_input_doc("esm2-embedding")
ToolRegistry.get_config_doc("esm2-embedding")
ToolRegistry.get_output_doc("esm2-embedding")
```

`get_tool_docs()` returns one registered tool's README section plus toolkit notes and parsed license metadata by default. Pass `include_toolkit_notes=False` when only tool-specific prose is needed.

## Schemas and Examples

```python
ToolRegistry.get_schemas("esm2-embedding")
ToolRegistry.get_input_schema("esm2-embedding")
ToolRegistry.get_config_schema("esm2-embedding")
ToolRegistry.get_output_schema("esm2-embedding")
ToolRegistry.get_example_input("esm2-embedding")
ToolRegistry.get_example_config("miranda-scan")
```

`example_input()` values are minimal valid `Input` objects, useful for smoke tests, notebooks, and script templates. They contain real inputs, which can reach hundreds of KB for structure tools
and tools that require sequences of a fixed context length. Those inputs
cannot simply be shortened. For example, `BorzoiInput` requires exactly
524,288 bp. When you only need the symbol names and required field names, use `proto-tools signature <tool>`, which renders a fixed few hundred bytes for every tool.

A few examples cannot run on a default config, because part of the request belongs in the config, such as miranda's microRNA
queries or the reference genome a variant scorer reads. Those tools declare `example_config=`, a factory returning the config values the example needs. `get_example_config()` returns them, or `{}` for every other tool. `run_tool(use_example=True)` merges them under whatever config the caller passes, field by field.

## Citation, Links, License, and Access

```python
ToolRegistry.get_citation("esm2-embedding")
ToolRegistry.get_doi("esm2-embedding")
ToolRegistry.get_links("esm2-embedding")
ToolRegistry.get_license("esm2-embedding")
ToolRegistry.get_version("esm2-embedding")
ToolRegistry.get_weights_access("esm3-embedding")
ToolRegistry.get_docs_url("esm2-embedding")
ToolRegistry.get_example_notebook_path("esm2-embedding")
```

`get_weights_access()` normalizes `license.yaml` into one of:

- `"open"`: weights are available without an additional access step.
- `"hf-gated"`: the user must accept provider terms and set `HF_TOKEN`.
- `"request"`: weights must be obtained from the provider out of band.

Check access before dispatching tools that load model weights.

`get_version()` returns the toolkit's current version from its `versions.yaml` (see `versioning.md`).

`"open"` describes how the weights are *obtained*, not how they may be *used*.
A tool can download its weights with no gate and still carry restrictive terms —
`alphafold3` fetches its parameters from a public Google URL but its weights
license bars commercial use and redistribution. For usage rights read
`get_license()` (`commercial_use`, `redistribution`, `weights.text`), not
`get_weights_access()`.

## Outages

`ToolSpec.outages` lists declared upstream outages (`proto_tools/utils/outage.py`), each with
`reason`, `since`, `tracking_url`, and `affects` (`None` for the whole tool, or the affected mode).
It is serialized, so `catalog --json` carries it. On the agent surface, `get_tool_schema` and
`get_tool_info` always include `outages`, and `list_tools`/`search_tools` entries include it
(plus an `Outage:` line in `note`) when any is declared. The CLI marks such tools `(OFFLINE)` or
`(DEGRADED: <affects>)`. A call that reaches an outage raises `OutageError` before dispatch.
See `notes/error-handling.md`.

## Calling a Tool

Every registered tool follows the same shape, where the `Input` and `Config` together feed the `run_*()` call that produces an `Output`:

<img src="assets/finding-tools/call-shape.svg" alt="Input and Config together feed run_*(), which produces Output." width="520">

```python
from proto_tools.tools.masked_models.esm2 import (
    ESM2EmbeddingsConfig,
    ESM2EmbeddingsInput,
    run_esm2_embeddings,
)

result = run_esm2_embeddings(
    ESM2EmbeddingsInput(sequences=["MKTLIIA..."]),
    ESM2EmbeddingsConfig(model_checkpoint="esm2_t33_650M_UR50D"),
)
```

Equivalent lookup through the registry:

```python
spec = ToolRegistry.get("esm2-embedding")
Input = spec.input_model
Config = spec.config_model
run_tool = spec.function

result = run_tool(Input(sequences=["MKTLIIA..."]), Config())
```

`Config` is optional at the public call site, since the decorator supplies defaults. Output models inherit standard metadata (`tool_id`, `tool_version`, `execution_time`, `success`, `errors`) plus tool-specific payload fields. `tool_version` is covered in `versioning.md`.

## Persistence and Devices

Tool calls dispatch into isolated environments by default when a toolkit has a `standalone/` directory. For repeated or batched calls, use persistence or tool pools so models and environments stay warm. See `notes/tool-environments.md` for environment setup and device movement, and the guides for runtime examples.

GPU tools default to `device="cuda"` when their config supports device selection. Before dispatch, inspect `ToolSpec.uses_gpu`, list CPU/GPU subsets through the registry, and check storage and access requirements.

The CLI and MCP server use the same device selection for calls on this machine
(`proto-tools run`, `device="local"`, or a tool that must run here). An explicit
`device` in the config takes precedence. Otherwise the tool keeps its default
(`cuda` for GPU tools) when a GPU is visible and uses `cpu` when none is. A tool that cannot run on CPU (such as `progen3-*`) then fails with an error saying it needs a GPU.

## JSON and Wire Consumers

Registry docs, schemas, example inputs, and outputs are Pydantic or JSON-serializable objects:

```python
ToolRegistry.get_tool_docs("esm2-embedding").model_dump_json()
ToolRegistry.get_config_doc("esm2-embedding").model_dump_json()
ToolRegistry.get_schemas("esm2-embedding")
```

Output fields must remain primitives, lists, dictionaries, or nested Pydantic models so JSON Schema generation and wire-protocol consumers stay reliable.
