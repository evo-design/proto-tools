# Introduction to proto-tools

This directory holds the developer reference notes for proto-tools, one per area of the codebase.

proto-tools is a library of typed bioinformatics tool wrappers. It gives every
tool, from sequence and structure prediction to ligand, genomic, and
publication/database lookups, a uniform Python API with validated input and
output schemas, generated documentation, citations and licenses, and an
isolated execution environment so heavy or conflicting dependencies never
collide.

Each note below is the canonical source for one area. Start here to find where a
topic is covered, then read the source and tests for the final word on
signatures and behavior.

## Setup and environments

- `storage.md`: `PROTO_HOME`, `PROTO_MODEL_CACHE`, where model weights live, shared weights, and per-tool overrides.
- `tool-environments.md`: how isolated tool environments are built, plus compute dependency management (GCC/nvcc), caches, binaries, overriding a tool's packaged env, and the `to_device()` protocol.
- `troubleshooting.md`: working around cluster-specific problems (failed env builds, old glibc/containers, storage quotas, GPU scheduling).
- `gated-models.md`: gated models and software (AlphaGenome, SpliceAI2, X3DNA), accepting licenses, and authenticating with HuggingFace.

## Runtime and behavior

- `finding-tools.md`: discovering, inspecting, and calling tools through the `ToolRegistry`, and the shared CLI/MCP surface, covering identifier resolution, schemas, docs extraction, JSON surfaces, gated weights, and run functions.
- `tool-persistence.md`: keeping model workers warm across calls, covering the worker cache hierarchy, the dispatch resolution paths, `persist()` / `persist_tool()` / `get()`, config-change restarts, `ToolPool` fan-out, and timeouts.
- `backends.md`: execution backends, covering the `BackendSpec` registry, the `backend` field on every config, per-backend devices, the `backend_incompatible_values` field marker and `backend_incompatible_combinations`, `GPUToolConfig`, resolution order, and the typed refusals.
- `device-management.md`: how `DeviceManager` places workers on GPUs, covering device strings, the allocation map, LRU eviction and offload strategies, managed devices, and one-shot leases.
- `error-handling.md`: the `@tool` raise-by-default policy, opt-in capture mode (`PROTO_CAPTURE_ERRORS`), and the `MissingAssetError` carve-out.
- `logging.md`: the worker logging architecture, status updates, verbosity control, and third-party progress-bar handling.
- `versioning.md`: toolkit versions, the source hash that pins them, bump rules, the version field on every output, and finding the commit behind a version.
- `seeding.md`: seed management for stochastic tools, how seeds interact with caching and dedup, and per-item RNG advancement.
- `gradients.md`: the shared relaxed-sequence gradient contract — temperature semantics, probability-mode validation, the `SequenceLogits` hierarchy, the `soft`/`hard` relaxation formula and the implementations behind it, and the contract tests.
- `model-taste.md`: choosing models and validators for biological design tasks, common model failure modes, and confidence labels.
- `modal-deployment.md`: how `device="modal"` works end to end, covering the app manifest, image construction, standalone overrides, fingerprinting and drift detection, the transport envelope, live progress streaming, remote capability guards, and where Modal credentials are read from (including `proto-tools doctor`).

## Contributing

- `testing.md`: test structure, assertions, markers, and naming conventions.
- `external-toolkits.md`: defining toolkits in a package outside proto-tools, covering layout, naming rules, environment naming, local-only dispatch, and packaging.
