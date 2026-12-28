"""Tool implementations behind the hosted MCP server and the CLI, kept free of MCP decorators."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import TYPE_CHECKING, Any

from proto_tools.backends import REFERENCE, IncompatibleInputError
from proto_tools.mcp.device import Device, is_remote

if TYPE_CHECKING:  # imported for the annotation only; the runtime import stays inside deploy_tool
    from proto_tools.modal.deploy import ModalTokens
    from proto_tools.tools.tool_registry import ToolSpec
from proto_tools.utils.base_config import BaseConfig, refuse_incompatible_inputs
from proto_tools.utils.entry_checks import entry_checks_are_skipped
from proto_tools.utils.http_session import ProviderUnavailableError
from proto_tools.utils.modal_status import credentials_checked, deployed_apps
from proto_tools.utils.outage import OutageError, active_outage

logger = logging.getLogger(__name__)

# Fields large enough to hurt an agent's context if returned inline. Anything
# longer than this is written to disk and replaced with a path.
INLINE_CHAR_LIMIT = 2_000

# Where run_tool writes large outputs when the caller does not choose.
DEFAULT_OUTPUT_DIR = Path.cwd() / "proto_tools_outputs"


def _registry() -> dict[str, tuple[str, str]]:
    from proto_tools.modal.client import available_tools

    return available_tools()


def _app_for(tool_key: str) -> str:
    from proto_tools.modal.manifest import get_app_name_for_service

    service, _method = _registry()[tool_key]
    return get_app_name_for_service(service)


def app_for_tool(tool_key: str) -> str | None:
    """Return the Modal app serving ``tool_key``, or ``None`` if it serves none."""
    try:
        return _app_for(tool_key)
    except KeyError:
        return None


def _all_registered() -> set[str]:
    """Every tool key in the registry, deployable or not."""
    from proto_tools.tools import ToolRegistry

    return {spec.key for spec in ToolRegistry.list_all()}


def runs_in_process(tool_key: str) -> bool:
    """Report whether a call to ``tool_key`` on a remote device is answered here instead.

    A ``local_only`` tool always runs on this machine. An ``in_process`` tool needs neither a GPU
    nor an isolated environment, so it runs here when it has no deployment.
    Such tools can still be deployed, as those served by ``InProcessService`` are.
    This matches the tool wrapper's routing decision.

    Config-dependent redirects — a search mode that is an HTTP call — are excluded, because
    whether they apply depends on a config the caller has not written yet.
    """
    from proto_tools.tools import ToolRegistry

    spec = ToolRegistry.get(tool_key)
    if spec.local_only:
        return True
    return spec.in_process and not spec.has_deployment


def answered_in_process_keys() -> set[str]:
    """Return the tools a remote session answers here rather than dispatching."""
    from proto_tools.tools import ToolRegistry

    return {spec.key for spec in ToolRegistry.list_all() if runs_in_process(spec.key)}


def deployed_keys(device: Device, *, environment: str | None = None, client: Any | None = None) -> set[str]:
    """Return the tools ``device`` actually serves, ignoring anything answered in-process.

    ``environment`` and ``client`` name whose workspace to ask about. Omitted, the question is
    answered for this process, which is what a local session wants. A server answering for
    someone else must pass theirs, or it reports its own deployments as though they were the
    caller's.
    """
    if device == "local":
        return set()
    live = deployed_apps(environment=environment, client=client)
    return {key for key in _registry() if _app_for(key) in live}


def available_keys(device: Device, *, environment: str | None = None, client: Any | None = None) -> set[str]:
    """Return the tool keys that can actually run on ``device``."""
    if device == "local":
        # Every registered tool runs here: a standalone env builds on first use, so availability
        # is a question of time and disk rather than of what has been provisioned in advance.
        return _all_registered()
    return deployed_keys(device, environment=environment, client=client) | answered_in_process_keys()


def workspace_info(
    device: Device = "modal", *, environment: str | None = None, client: Any | None = None
) -> dict[str, Any]:
    """Report where calls will land, and whether the caller can deploy there.

    ``environment`` and ``client`` describe whose workspace to report on. Omitted, this describes
    the process's own, which is what a local session wants.
    """
    if device == "local":
        from proto_tools.tools import ToolRegistry
        from proto_tools.utils.device import visible_gpus
        from proto_tools.utils.proto_home import get_proto_home

        gpus = len(visible_gpus("cuda"))
        return {
            "device": "local",
            "authenticated": True,  # nothing to authenticate against
            "tools_total": len(ToolRegistry.list_all()),
            "gpus_visible": gpus,
            "proto_home": str(get_proto_home()),
            "deployable": False,
            "note": (
                "Tools run in this process. Each builds its standalone environment and downloads "
                "its weights on first use, so a first call can be slow."
                + ("" if gpus else " No GPU is visible, so GPU-only tools cannot run here.")
            ),
        }

    import modal

    from proto_tools.modal.app import resolve_environment
    from proto_tools.modal.manifest import APP_BUCKETS

    try:
        # A caller-supplied client already carries credentials; only the process needs checking.
        if client is None:
            modal.Client.from_env()  # raises when no credentials are configured
    except Exception as exc:
        return {
            "device": "modal",
            "authenticated": False,
            "error": f"{type(exc).__name__}: {exc}",
            "hint": (
                "Interactive shell: run `modal token new` (writes ~/.modal.toml). "
                "Container, CI, or agent sandbox: set the MODAL_TOKEN_ID and "
                "MODAL_TOKEN_SECRET environment variables instead — a token file written "
                "outside this process is not visible to it."
            ),
            "credentials_checked": credentials_checked(),
        }

    # Modal exposes no public reader for the active profile: ``config_profiles()`` lists them all
    # and ``config_set_active_profile`` writes one, but nothing returns the current one. Read the
    # private name defensively and outside the block above, so a Modal rename costs this label
    # rather than reporting a working install as unauthenticated.
    workspace = getattr(modal.config, "_profile", None) or "(unknown)"

    from proto_tools.modal.app import environment_exists

    resolved = resolve_environment(environment)
    # Asked before counting, because an environment that does not exist counts zero apps and
    # reads as "nothing deployed yet" — which sends the caller off to deploy into a place that
    # cannot receive it. The one-time setup is the actual answer.
    if environment_exists(resolved, client) is False:
        return {
            "device": "modal",
            "authenticated": True,
            "workspace": workspace,
            "environment": resolved,
            "environment_exists": False,
            "deployable": False,
            "error": f"Modal environment {resolved!r} has not been created in this workspace.",
            "hint": f"Create it with: proto-tools deploy --create-env --env {resolved}",
        }

    deployed = deployed_apps(environment=resolved, client=client)
    return {
        "device": "modal",
        "authenticated": True,
        "workspace": workspace,
        "environment": resolved,
        "environment_exists": True,
        "apps_deployed": len(deployed),
        "apps_available": len(APP_BUCKETS),
        "tools_total": len(_registry()),
        "deployable": True,
    }


def list_tools(
    deployed_only: bool = True,
    category: str | None = None,
    device: Device = "modal",
    *,
    environment: str | None = None,
    client: Any | None = None,
) -> list[dict[str, Any]]:
    """List tools, flagged by whether they can actually run on ``device``.

    Defaults to available-only: an agent choosing from the full catalogue will
    pick tools that cannot run and hit an error it cannot resolve itself.

    Each entry carries what choosing between tools needs — category, summary, and whether it
    wants a GPU — so a caller can pick one without fetching a schema per candidate.

    "Available" is wider than "deployed". A tool needing no GPU and no environment, or one that
    can never be deployed, is answered in this process instead, so it runs on a remote device
    too. Those carry ``runs_in_process`` to explain why they are usable without a deployment.

    When using ``modal``, "deployed" means deployed in your workspace, which you can change.
    """
    from proto_tools.tools import ToolRegistry

    if category is not None:
        known = sorted({spec.category for spec in ToolRegistry.list_all()})
        if category not in known:
            return [{"ok": False, "error": f"no category named {category!r}", "categories": known}]

    available = available_keys(device, environment=environment, client=client)
    in_process = set() if device == "local" else answered_in_process_keys()
    # Resolved once: on ``modal`` this reads the live app list, which is a network call.
    deployed = deployed_keys(device, environment=environment, client=client)
    # The catalogue itself differs by device: the dispatch table lists what a container could
    # serve, which is the right universe for a remote backend but omits the tools answered here.
    catalogue = available if device == "local" else set(_registry()) | in_process
    out = []
    for key in sorted(catalogue):
        is_available = key in available
        if deployed_only and not is_available:
            continue
        spec = ToolRegistry.get(key)
        if category is not None and spec.category != category:
            continue
        entry: dict[str, Any] = {
            "tool_key": key,
            "category": spec.category,
            "summary": spec.description,
            "uses_gpu": spec.uses_gpu,
            "available": is_available,
        }
        # Both halves matter to a caller deciding what to do next: that no deployment is needed,
        # and why -- which is where a tool says it runs for hours.
        notes = ["Runs in this session; no deployment is needed."] if key in in_process else []
        if spec.local_only:
            notes.append(spec.local_only)
        notes.extend(f"Outage: {o.describe()}" for o in spec.outages)
        if spec.outages:
            entry["outages"] = _outages(spec)
        if notes:
            entry["note"] = " ".join(notes)
        if key in in_process:
            entry["runs_in_process"] = True
        if device == "modal":
            entry["app"] = app_for_tool(key)
            entry["deployed"] = key in deployed
        out.append(entry)
    return out


def catalogue(
    deployed_only: bool = True,
    category: str | None = None,
    device: Device = "modal",
    *,
    environment: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Return :func:`list_tools` in the envelope every surface answers with.

    Entries sit under ``tools``, the same key :func:`search_tools` uses, with ``n_total`` beside
    them. An unknown category comes back as that error result on its own rather than wrapped.
    """
    found = list_tools(
        deployed_only=deployed_only, category=category, device=device, environment=environment, client=client
    )
    if len(found) == 1 and found[0].get("ok") is False:
        return found[0]
    return {"tools": found, "n_total": len(found)}


# The vocabulary an agent reaches for rarely matches a tool's own wording:
# nobody searching for a structure comparison types "alignment". Substring
# matching cannot bridge that, so map the common cases explicitly. A word can map to several
# forms when catalogues word the same idea differently ("mutagenesis", "mutation").
_SYNONYMS: dict[str, tuple[str, ...]] = {
    "compare": ("align",),
    "comparison": ("align",),
    "superimpose": ("align",),
    "fold": ("structure",),
    "folding": ("structure",),
    "predict": ("prediction",),
    "design": ("design",),
    "embed": ("embedding",),
    "mutate": ("mutagenesis", "mutation"),
    "similarity": ("align",),
}

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "for",
        "to",
        "and",
        "or",
        "with",
        "that",
        "can",
        "how",
        "what",
        "which",
        "do",
        "does",
        "i",
        "my",
        "me",
        "two",
        "some",
        "any",
        "at",
        "by",
        "from",
        "in",
        "into",
        "is",
        "it",
        "its",
        "on",
        "use",
        "using",
    }
)


def _stem(term: str) -> str:
    """Crudely singularise, so "structures" matches a description saying "structure"."""
    return term[:-1] if len(term) > 4 and term.endswith("s") and not term.endswith("ss") else term


def _tokens(text: str) -> set[str]:
    """Split a field into stemmed words, so matching is per word rather than per substring."""
    return {_stem(word) for word in re.split(r"[^a-z0-9]+", text.lower()) if word}


# Where a term matched, strongest first, and a whole word ahead of a fragment of one.
_KEY_WORD, _KEY_PART = 10, 6
_CATEGORY_WORD, _CATEGORY_PART = 6, 4
_SUMMARY_WORD, _SUMMARY_PART = 2, 1
# Bonus for a tool whose whole category the query named.
_CATEGORY_COVERAGE = 12
# Below this, a fragment match is noise: "dna" appears inside a dozen unrelated words.
_MIN_PART_LEN = 4


def _field_score(term: str, tokens: set[str], word: int, part: int) -> int:
    """Score one term against one field, by how much of a word it matched."""
    if term in tokens:
        return word
    if len(term) >= _MIN_PART_LEN and any(term in token for token in tokens):
        return part
    return 0


def _tool_score(forms: list[set[str]], key: set[str], category: set[str], summary: set[str]) -> int:
    """Score one tool against the query, as a relevance out of 100.

    Each term scores against the strongest field it matched. Normalising by the best a tool
    could have scored keeps the range wide enough to tell a near-exact match from a
    coincidental keyword overlap, which a sum of small integers does not.
    """
    total = sum(
        max(
            max(
                _field_score(term, key, _KEY_WORD, _KEY_PART),
                _field_score(term, category, _CATEGORY_WORD, _CATEGORY_PART),
                _field_score(term, summary, _SUMMARY_WORD, _SUMMARY_PART),
            )
            for term in form
        )
        for form in forms
    )
    if total and category:
        asked = sum(
            1 for token in category if any(_field_score(term, {token}, 1, 1) for form in forms for term in form)
        )
        total += _CATEGORY_COVERAGE * asked // len(category)
    return min(100, round(100 * total / (_KEY_WORD * len(forms))))


def search_terms(query: str) -> list[set[str]]:
    """Turn a natural-language query into the term forms ``search_score`` matches.

    Stopwords and single letters are dropped and each word is stemmed. A word with synonyms
    keeps its literal form next to them: rewriting "fold" to "structure" alone would discard the
    literal token that matches esmfold and foldseek in a key.

    Args:
        query (str): Natural-language query, e.g. ``"compare two protein structures"``.

    Returns:
        list[set[str]]: One set of alternative forms per kept word; empty when nothing is left.

    Examples:
        >>> search_terms("fold a protein")  # [{'fold', 'structure'}, {'protein'}]
    """
    terms = [_stem(t) for t in re.split(r"[^a-z0-9]+", query.lower()) if t not in _STOPWORDS and len(t) > 1]
    return [{t, *(_stem(s) for s in _SYNONYMS.get(t, ()))} for t in terms]


def search_score(terms: list[set[str]], key: str, category: str = "", summary: str = "") -> int:
    """Score one entry against ``search_terms`` output, as a relevance out of 100.

    The ranking ``search_tools`` uses, exposed so other catalogues (e.g. proto-language's
    component search) rank a query the same way.

    Args:
        terms (list[set[str]]): Term forms from ``search_terms``.
        key (str): The entry's key; a match here weighs most.
        category (str): The entry's category; naming the whole category earns a bonus.
        summary (str): Free text describing the entry; a match here weighs least.

    Returns:
        int: Relevance from 0 (no term matched) to 100.

    Examples:
        >>> search_score(search_terms("esmfold"), "esmfold-prediction", "structure_prediction")  # 100
    """
    if not terms:
        return 0
    return _tool_score(terms, _tokens(key), _tokens(category), _tokens(summary))


def _no_match_hint() -> str:
    """Say what to do next, so an empty result does not read as "no such capability"."""
    from proto_tools.tools import ToolRegistry

    categories = ", ".join(sorted({spec.category for spec in ToolRegistry.list_all()}))
    return f"Nothing matched. Browse instead with list_tools(category=...); the categories are: {categories}."


def search_tools(
    query: str,
    deployed_only: bool = True,
    limit: int = 10,
    device: Device = "modal",
    *,
    environment: str | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Find tools by keyword, best match first.

    Matches per term rather than on the whole string: agents ask in natural
    language ("compare two protein structures"), and a literal substring
    search returns nothing for those, which reads as "no such tool exists"
    rather than "rephrase".

    Returns the top ``limit`` under ``tools``, each carrying the ``score`` out of 100 it ranked
    on, with ``n_total`` for how many matched in all. Broad queries match half the catalogue,
    and an agent that cannot tell first place from fiftieth pays for the whole list to find out.

    Take the key to run from each entry's ``tool_key``. A display name is not a key.
    """
    forms = search_terms(query)
    if not forms:
        return {"tools": [], "n_total": 0, "hint": _no_match_hint()}

    scored = []
    for entry in list_tools(deployed_only=deployed_only, device=device, environment=environment, client=client):
        score = search_score(forms, entry["tool_key"], entry.get("category") or "", entry.get("summary") or "")
        if score:
            scored.append((score, entry))

    # Key order after score, so a tie ranks the same way twice rather than by registry order.
    scored.sort(key=lambda pair: (-pair[0], pair[1]["tool_key"]))
    found = {"tools": [{**entry, "score": score} for score, entry in scored[:limit]], "n_total": len(scored)}
    if not scored:
        found["hint"] = _no_match_hint()
    return found


def _unknown_key(tool_key: str) -> dict[str, Any]:
    """Describe an unresolvable tool key as a result the caller can act on.

    Returned rather than raised: a raise becomes an MCP protocol error, which reads as
    "this call is broken" instead of "try another argument". Guessing a key is the most
    likely mistake an agent makes, because the key is the one thing it has to invent.
    """
    from proto_tools.tools import ToolRegistry

    return {
        "ok": False,
        "error": f"no tool with key {tool_key!r}",
        "did_you_mean": ToolRegistry.suggest_keys(tool_key),
        "hint": (
            "Tool keys are '<model>-<action>', for example 'esmfold-prediction'. Call search_tools() to find one."
        ),
    }


def _outages(spec: ToolSpec) -> list[dict[str, Any]]:
    """A tool's declared outages, JSON-ready (the ``when`` predicate is not serialized)."""
    return [o.model_dump(mode="json") for o in spec.outages]


def get_tool_schema(tool_key: str) -> dict[str, Any]:
    """Return the input, config and output JSON schemas for one tool, and whether it has an example.

    ``has_example`` makes the next step decidable from this call: asking for an example that does
    not exist is a wasted round trip, and not asking because none was expected is a guessed payload.
    ``outages`` lists declared upstream outages; ``run_tool`` refuses a call that reaches one, so
    they are here, on the call made before every run, rather than only in the catalogue.
    """
    from proto_tools.tools import ToolRegistry

    try:
        spec = ToolRegistry.get(tool_key)
    except (ValueError, KeyError):
        return _unknown_key(tool_key)
    return {
        "tool_key": tool_key,
        "description": (spec.description or "").strip(),
        "input_schema": spec.input_model.model_json_schema(),
        "config_schema": spec.config_model.model_json_schema(),
        "output_schema": spec.output_model.model_json_schema(),
        "has_example": ToolRegistry.get_example_input(tool_key) is not None,
        "outages": _outages(spec),
    }


def _elide(value: Any, key: str = "") -> Any:
    """Replace bulky leaves with a description of what they hold.

    An example exists to show *shape*. Structure tools carry entire PDB files
    in theirs — tens of thousands of characters that tell a caller nothing it
    could not infer from a placeholder, and that overflow a context window.

    Elided structure content says a path is accepted, because the placeholder otherwise reads
    as "inline this much text to call me", and an agent either does that or gives up on the
    tool. ``key`` carries the field the value sat under, so only the fields that really take a
    path say so.
    """
    if isinstance(value, dict):
        return {k: _elide(v, k) for k, v in value.items()}
    if isinstance(value, list):
        if len(value) > 3:
            return [_elide(v, key) for v in value[:3]] + [f"<… {len(value) - 3} more items>"]
        return [_elide(v, key) for v in value]
    if isinstance(value, str) and len(value) > 200:
        if key == "structure":
            return (
                f"<{len(value):,} characters elided — a file path or http(s) URL is accepted "
                f"instead, here or in place of the whole field, e.g. '/path/to/structure.pdb'>"
            )
        return f"<{len(value):,} characters elided — see run_tool(use_example=True)>"
    return value


def get_tool_example(tool_key: str) -> dict[str, Any] | None:
    """Return the tool's canonical example input, or ``None`` if it declares none.

    Bulky values are elided: this shows the shape to build a call, not a
    payload to copy. To run the example as-is, use
    ``run_tool(tool_key, use_example=True)``.
    """
    from proto_tools.tools import ToolRegistry

    try:
        example = ToolRegistry.get_example_input(tool_key)
    except (ValueError, KeyError):
        return _unknown_key(tool_key)
    return None if example is None else _elide(example.model_dump(mode="json"))


#: Where the implementations live, for a caller who wants to read the one that produced their result.
SOURCE_REPO = "https://github.com/evo-design/proto-tools"


def _source_url(source_file: str | Path | None) -> str | None:
    """The toolkit directory a tool is implemented in, as a URL.

    Every tool lives at ``proto_tools/tools/{category}/{toolkit}/``, so the directory is derived
    from the registered source path rather than reassembled from the key -- a key does not always
    split into its toolkit ("esm-if1-sample" is one toolkit and a two-word action).

    The last ``proto_tools`` component is the package root: a checkout is usually inside a directory
    of a similar name, so the first match would climb one level too high.
    """
    if not source_file:
        return None
    parts = Path(source_file).parts
    if "proto_tools" not in parts:
        return None
    root = len(parts) - 1 - parts[::-1].index("proto_tools")
    return f"{SOURCE_REPO}/tree/main/{'/'.join(parts[root:-1])}"


def get_tool_info(tool_key: str) -> dict[str, Any]:
    """Where a tool comes from: who built the model, how to cite it, and the code that runs it.

    Separate from ``get_tool_schema``, which answers "what arguments does this take" and is called
    before every run. This answers "what is this and who should be credited", which is wanted when
    reporting a result rather than producing one, so folding it into the schema would enlarge the
    most frequent call for the sake of the least frequent need.

    ``source`` is this project's implementation -- the wrapper, its environment and its example.
    ``links`` are the model's own: its authors' repository, paper and published weights.
    ``license`` is the parsed ``license.yaml`` (code and weight terms, commercial use), or ``None``
    when the toolkit ships none; ``weights_access`` is how the weights are obtained: ``"open"``,
    ``"hf-gated"`` or ``"request"``. ``outages`` lists declared upstream outages.
    """
    from proto_tools.tools import ToolRegistry

    try:
        spec = ToolRegistry.get(tool_key)
    except (ValueError, KeyError):
        return _unknown_key(tool_key)

    return {
        "tool_key": tool_key,
        "description": spec.description,
        "category": spec.category,
        "source": _source_url(spec.source_file),
        "links": ToolRegistry.get_links(tool_key) or {},
        "bibtex": ToolRegistry.get_citation(tool_key),
        "doi": ToolRegistry.get_doi(tool_key),
        "docs_url": ToolRegistry.get_docs_url(tool_key),
        "license": ToolRegistry.get_license(tool_key),
        "weights_access": ToolRegistry.get_weights_access(tool_key),
        "outages": _outages(spec),
    }


def _spill_path(output_dir: Path, key_path: str, suffix: str) -> Path:
    """Return the path to spill one oversized field to, creating the directory on first use.

    Created here rather than before the call, so a result that fits inline leaves no empty
    directory behind in the caller's working directory.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{key_path.replace('.', '_') or 'value'}.{suffix}"


def _summarize(value: Any, key_path: str, output_dir: Path) -> Any:
    """Replace oversized leaves with a file path, recursing through containers."""
    if isinstance(value, dict):
        return {k: _summarize(v, f"{key_path}.{k}" if key_path else k, output_dir) for k, v in value.items()}
    if isinstance(value, list):
        items = [
            _summarize(v, f"{key_path}.{i}" if key_path else str(i), output_dir) if isinstance(v, dict) else v
            for i, v in enumerate(value)
        ]
        rendered = json.dumps(items, default=str)
        if len(rendered) <= INLINE_CHAR_LIMIT:
            return items
        # Many small items: nothing left to spill individually, so the list goes out whole.
        path = _spill_path(output_dir, key_path, "json")
        path.write_text(rendered)
        return {"_saved_to": str(path), "_kind": "json", "_items": len(value), "_bytes": len(rendered)}
    if isinstance(value, str) and len(value) > INLINE_CHAR_LIMIT:
        path = _spill_path(output_dir, key_path, "txt")
        path.write_text(value)
        return {"_saved_to": str(path), "_kind": "text", "_bytes": len(value)}
    return value


def _setup_errors(device: Device) -> tuple[type[Exception], ...]:
    """Exceptions meaning "this cannot run as configured", rather than "the tool failed"."""
    if device == "local":
        # Nothing to configure: a failure here is the tool's own, reported as such.
        return ()
    from proto_tools.modal.client import ModalDispatchError

    return (ModalDispatchError,)


def _with_local_device(cfg: Any, local_device: str, device_chosen: bool) -> Any:
    """Return ``cfg`` on ``local_device``, still reading as the default when the caller set no device."""
    local = cfg.model_copy(update={"device": local_device})
    if not device_chosen:
        local.model_fields_set.discard("device")
    return local


def _dispatch(
    device: Device,
    tool_key: str,
    payload: Any,
    cfg: Any,
    *,
    environment: str | None = None,
    client: Any | None = None,
    progress_partition: str | None = None,
    local_device: str = "cpu",
    device_chosen: bool = True,
) -> tuple[Any, Device]:
    """Route one call to the backend ``device`` names, and report where it ran.

    ``local_device`` is the device for a call answered in this process: the caller's, or the tool's
    default, which the registry resolves. A ``device="local"`` call arrives with it already in ``cfg``.
    ``device_chosen`` says whether the caller set it; a default keeps its cpu fallback when answered here.

    This process can always answer a call itself, and for some tools that is the only correct
    answer. Which tools that covers is a property of the
    tool rather than a choice for the caller, so the answer comes from the registry and the config,
    the same three questions the tool wrapper asks for a direct call.

    Returns:
        tuple[Any, Device]: The tool's output, and the device it actually ran on. The two differ
            whenever a tool that cannot run remotely was asked for on a remote device.
    """
    from proto_tools.tools import ToolRegistry

    spec = ToolRegistry.get(tool_key)
    if device == "local":
        return spec.function(payload, cfg), "local"

    # An in_process tool has no GPU and no environment, so a deployment is optional. The wrapper
    # decides between dispatching and running here on whether one exists; ``runs_in_process`` asks
    # the same question, so the reported device matches where the call actually went.
    if spec.in_process:
        ran_on: Device = "local" if runs_in_process(tool_key) else device
        return spec.function(payload, cfg), ran_on
    # A search mode whose implementation is an HTTP call is answered from here. Otherwise the
    # call would look for a deployment that such a tool has no reason to have.
    if (reason := cfg.local_execution_reason(device)) is not None:
        logger.info("Tool %s: %s Running in this process instead.", tool_key, reason)
        cfg = _with_local_device(cfg, local_device, device_chosen)
        return spec.function(payload, cfg), "local"
    # Declared undeployable. Its inputs live on this machine, so running it here answers the
    # call instead of naming a deployment that will never exist.
    if spec.local_only is not None:
        logger.info("Tool %s: %s Running in this process instead.", tool_key, spec.local_only)
        cfg = _with_local_device(cfg, local_device, device_chosen)
        return spec.function(payload, cfg), "local"

    from proto_tools.modal.client import dispatch_preprocessed_to_modal, dispatch_to_modal
    from proto_tools.modal.preprocess import offload_reason

    # A call that would wait on a remote service before its GPU starts waits on a CPU container.
    dispatch = dispatch_preprocessed_to_modal if offload_reason(cfg, payload) else dispatch_to_modal
    return (
        dispatch(
            tool_key,
            payload,
            cfg,
            environment=environment,
            client=client,
            progress_partition=progress_partition,
        ),
        device,
    )


def _unavailable(error: str) -> dict[str, Any]:
    """Explain a setup failure in terms the caller can act on.

    Only ``modal`` has setup failures, and their remedy is a deployment the user can perform, so
    the message carries the command and ``needs_human``.
    """
    return {"error": error, "needs_human": True}


def run_tool(
    tool_key: str,
    inputs: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    output_dir: str | None = None,
    use_example: bool = False,
    device: Device = "modal",
    *,
    environment: str | None = None,
    client: Any | None = None,
    progress_partition: str | None = None,
) -> dict[str, Any]:
    """Run a tool and return its result, with large fields written to disk.

    Blocks until the tool finishes. Most tools return in seconds once a
    container is warm, but a few are genuinely long-running — see the tool
    description before calling.

    ``use_example=True`` runs the tool's canonical example input, with any config values the
    example needs, so a caller can exercise a tool without materialising inputs that may be very
    large. Config the caller passes still wins, field by field.

    A structure input takes a file path or an http(s) URL where the schema shows an object,
    so chaining one tool's output file into the next never reads it into the call. This is not
    uniform across bulky inputs: an MSA takes its content, and a path is rejected.

    A failure a third-party service caused carries ``provider``, the service's name, so a caller
    can say the request was not at fault and that retrying later can help.
    """
    from proto_tools.tools import ToolRegistry

    try:
        spec = ToolRegistry.get(tool_key)
    except (ValueError, KeyError):
        return _unknown_key(tool_key)
    if use_example:
        example = ToolRegistry.get_example_input(tool_key)
        if example is None:
            return {"ok": False, "error": f"{tool_key!r} declares no example input; pass inputs explicitly."}
        inputs = example.model_dump(mode="json")
        # Some examples cannot run on a default config (miranda's microRNA queries live there).
        config = {**ToolRegistry.get_example_config(tool_key), **(config or {})}
    elif inputs is None:
        return {"ok": False, "error": "provide inputs, or pass use_example=True to run the canonical example."}

    config = config or {}
    try:
        payload = spec.input_model(**inputs)
        # The call's device is applied at construction, so validation sees the device it will run on.
        # A call answered here runs on the caller's device or the tool's default; the registry resolves "gpu"
        local_device = config.get("device", spec.config_model.model_fields["device"].default)
        cfg = spec.config_model(**({**config, "device": device} if is_remote(device) else config))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"invalid arguments: {exc}",
            "hint": f"Call get_tool_schema({tool_key!r}) for the expected shape.",
        }

    if not isinstance(cfg, BaseConfig):
        return {"ok": False, "error": f"config model is {type(cfg).__name__}, not a BaseConfig"}
    # The wrapper refuses these too, but the remote branches of _dispatch do not go through it.
    if (outage := active_outage(tool_key, spec.outages, payload, cfg)) is not None:
        return {"ok": False, "error": str(OutageError(tool_key, outage)), "outage": outage.model_dump(mode="json")}
    if not entry_checks_are_skipped() and (reason := cfg.invalid_input_reason(payload)) is not None:
        return {"ok": False, "error": reason}
    # The registry's wrapper asks this before dispatching, but this path does not go through it.
    # Without the check a setting the device cannot honour -- a local database on a remote
    # worker -- reaches a container and fails there instead.
    #
    # A call answered in this process never reaches a remote worker, so the refusal does not
    # apply; _dispatch runs it here, as a direct call through the wrapper does. That covers a tool
    # that is local_only and refuses remote devices by config (ncbi-reference-bundle), and a config
    # whose local_execution_reason answers it here (an HTTP-backed search mode).
    if is_remote(device) and not runs_in_process(tool_key) and cfg.local_execution_reason(device) is None:
        if (reason := cfg.remote_unsupported_reason(device)) is not None:
            return {"ok": False, "error": reason, "not_supported_on": device}
        # The same goes for an input rule, for the same reason: the remote branches of _dispatch do
        # not go through the wrapper. A call answered in this process does, and the wrapper asks the
        # rule against the backend it resolves there.
        from proto_tools.modal.client import container_device

        try:
            refuse_incompatible_inputs(cfg, payload, cfg.backend or REFERENCE, container_device(tool_key, device))
        except IncompatibleInputError as refusal:
            return {"ok": False, "error": refusal.reason}
    try:
        result, ran_on = _dispatch(
            device,
            tool_key,
            payload,
            cfg,
            environment=environment,
            client=client,
            progress_partition=progress_partition,
            local_device=local_device,
            device_chosen="device" in config,
        )
    except _setup_errors(device) as exc:
        return {"ok": False, **_unavailable(str(exc))}
    except ProviderUnavailableError as exc:
        return {"ok": False, "error": str(exc), "provider": exc.service}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}

    target = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR
    body = _summarize(result.model_dump(mode="json"), "", target)
    saved = [v["_saved_to"] for v in _walk_saved(body)]
    # ``ran_on`` because the two can differ: a tool that cannot run remotely is answered here even
    # in a Modal session, and the caller should not have to infer that from the timing.
    answer = {"ok": True, "tool_key": tool_key, "ran_on": ran_on, "result": body, "saved_files": saved}
    if drift := drift_for(tool_key, ran_on, environment=environment, client=client):
        answer["warnings"] = drift
    return answer


def drift_for(tool_key: str, ran_on: Device, *, environment: str | None = None, client: Any | None = None) -> list[str]:
    """Return drift warnings for a call that went to Modal, empty for one that did not.

    The dispatch path warns about drift too, but through ``warnings.warn`` and only once per
    process. That is right for a session on someone's laptop and wrong everywhere else: an MCP
    caller never sees the process's warnings, and on a server the first caller to reach a stale
    deployment consumes the warning for everyone after them. Returning it makes drift part of the
    answer, so every caller who is affected is told.

    Never raises -- :func:`drift_warnings` swallows its own failures, and a check that broke a
    successful run would be worse than a missed warning.
    """
    if ran_on != "modal":
        return []
    from proto_tools.modal.app import resolve_environment
    from proto_tools.modal.fingerprint import drift_warnings

    try:
        service, _method = _registry()[tool_key]
    except KeyError:
        return []
    # Resolved, because the dispatch resolved it too: a caller who named no environment ran in
    # proto-env, and reading the manifest from the ambient one compares against a deployment they
    # never called. Unresolved, this reports nothing in exactly the default configuration.
    return drift_warnings(tool_key, service, environment=resolve_environment(environment), client=client)


def _walk_saved(node: Any) -> list[dict[str, Any]]:
    """Collect the placeholder dicts written by :func:`_summarize`."""
    found: list[dict[str, Any]] = []
    if isinstance(node, dict):
        if "_saved_to" in node:
            return [node]
        for v in node.values():
            found += _walk_saved(v)
    elif isinstance(node, list):
        for v in node:
            found += _walk_saved(v)
    return found


async def deploy_tool(
    tool_key: str,
    environment: str,
    report: Callable[[str], Coroutine[Any, Any, None]],
    *,
    tokens: ModalTokens | None = None,
    client: Any | None = None,
) -> dict[str, Any]:
    """Deploy the Modal app serving one tool, after the caller has approved the spend.

    Approval is the caller's to obtain -- this runs the deploy and reports phases
    through ``report``. One app per call, and the environment is required rather
    than taken from the ambient one, so a deploy cannot land somewhere the caller
    did not name. The exception is a tool that preprocesses ahead of its GPU stage: when
    ``PreprocessService`` is not yet deployed there, its app is deployed too, and a failure to
    deploy it leaves the tool working, preprocessing on its GPU, with a ``warning`` saying so.

    Args:
        tool_key (str): Tool whose serving app to deploy.
        environment (str): Modal environment to deploy into. Resolved the same way a dispatch
            resolves it, so a deploy and the call that follows it name the same place.
        report (Callable[[str], Coroutine[Any, Any, None]]): Awaited with each build phase.
        tokens (ModalTokens | None): Deploy into the workspace these tokens name rather than this
            process's own. A server deploying for a caller passes theirs; a local session leaves
            this unset, because its workspace is already the caller's.
        client (Any | None): Modal client for recording fingerprints, opened from ``tokens`` when
            not given.

    Returns:
        dict[str, Any]: ``ok`` plus the app deployed, or an error carrying the end of the build
            output, since a caller who is not on this machine cannot read the log themselves.
    """
    import asyncio
    import contextlib
    import tempfile

    from proto_tools.modal.app import resolve_environment
    from proto_tools.modal.deploy import deploy_app

    try:
        app = _app_for(tool_key)
    except KeyError:
        return {"ok": False, "error": f"{tool_key!r} is not a tool this deployment serves."}

    # ``modal deploy`` omits --env entirely for an empty or absent name, which lands the app in
    # whichever environment the tokens make active. A dispatch resolves to proto-env instead, so
    # unresolved the caller watches a deploy succeed and the next call miss it.
    environment = resolve_environment(environment)

    loop = asyncio.get_running_loop()

    def emit(phase: str) -> None:
        # Called from the reader thread; hop back to the loop to send the notification. A caller
        # who disconnected mid-build leaves a closed loop, and raising here would abandon the
        # subprocess unwaited rather than let the deploy they paid for finish.
        with contextlib.suppress(RuntimeError):
            asyncio.run_coroutine_threadsafe(report(phase), loop)

    await report(f"deploying {app} to {environment}")
    # A directory per deploy, so concurrent callers deploying the same app do not share a log file.
    with tempfile.TemporaryDirectory(prefix="proto-tools-deploy-log-") as logs:
        ok = await asyncio.to_thread(
            deploy_app, app, environment, emit, tokens=tokens, client=client, log_dir=Path(logs)
        )
        if not ok:
            return {"ok": False, "app": app, "error": "deploy failed", "build_output": _log_tail(Path(logs))}
    result: dict[str, Any] = {"ok": True, "app": app, "environment": environment, "tool_key": tool_key}

    from proto_tools.modal.manifest import get_app_name_for_service
    from proto_tools.modal.preprocess import offloadable_tool_keys

    preprocess_app = get_app_name_for_service("PreprocessService")
    if tool_key not in offloadable_tool_keys() or app == preprocess_app:
        return result
    if await asyncio.to_thread(_preprocess_service_deployed, environment, client, tokens):
        return result
    await report(f"deploying {preprocess_app} to {environment}, so MSA searches wait on a CPU")
    with tempfile.TemporaryDirectory(prefix="proto-tools-deploy-log-") as logs:
        ok = await asyncio.to_thread(
            deploy_app, preprocess_app, environment, emit, tokens=tokens, client=client, log_dir=Path(logs)
        )
    if not ok:
        result["warning"] = (
            f"{tool_key} is deployed, but {preprocess_app} failed to deploy, so its MSA searches run on "
            f"its GPU container. Redeploy {tool_key} to retry."
        )
    return result


def _preprocess_service_deployed(environment: str, client: Any | None, tokens: ModalTokens | None) -> bool:
    """Whether ``PreprocessService`` resolves in ``environment``. A failed check reads as deployed.

    An older deployment of its app predates the service, so the service is looked up rather than
    the app. A check that fails for any reason other than absence must not set off a deploy.
    Opens a client from ``tokens`` when none is given; it blocks, so call this off the event loop.
    """
    import modal

    from proto_tools.modal.manifest import get_app_name_for_service

    app = get_app_name_for_service("PreprocessService")
    try:
        if client is None and tokens is not None:
            client = tokens.client()
        modal.Cls.from_name(app, "PreprocessService", environment_name=environment, client=client).hydrate()
    except modal.exception.NotFoundError:
        return False
    except Exception:
        logger.warning("Could not check for PreprocessService in %s", environment, exc_info=True)
    return True


#: Lines of build output returned when a deploy fails. Enough for the traceback Modal ends on,
#: short enough not to bury the rest of the response.
_LOG_TAIL_LINES = 40


def _log_tail(logs: Path) -> str:
    """Return the end of a deploy log, stripped of the frames that redraw a build tree.

    A build renders an animated tree, so the raw log is mostly the same lines written over and
    over. Reading it back means dropping those, or the tail is entirely spinner frames.

    The colour codes and the spinner glyph go too. ``for_display`` keeps both, because in a
    terminal they are what makes the build readable and show it is alive. Nothing here is watching
    it animate, so they are only noise around the message an agent has to read.
    """
    from proto_tools.modal.deploy import _ANSI_ESCAPE, _SPINNER_FRAME, RecentLines, for_display

    lines: list[str] = []
    for log in sorted(logs.glob("deploy.*.log")):
        try:
            raw = log.read_text(errors="replace")
        except OSError:
            continue
        seen = RecentLines()
        shown = (for_display(line + "\n", seen) for line in raw.splitlines())
        plain = (_ANSI_ESCAPE.sub("", text) for text in shown if text is not None)
        lines += [_SPINNER_FRAME.sub("", text).rstrip() for text in plain]
    return "\n".join(line for line in lines[-_LOG_TAIL_LINES:] if line)
