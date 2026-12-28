"""tests/_warm_workers.py.

Run each toolkit's tests together, and keep its persistent worker warm across test files.

Loading a model is most of what a GPU test costs. Files that opt into persistence
(``make_persistent_fixture``, or ``WARM_WORKERS = True`` for a file that serves several toolkits)
used to keep a worker only until the file ended, and a test that changed a ``reload_on_change``
field (a different checkpoint, say) restarted it. This plugin does two things:

1. **Order.** After collection, tool tests are sorted by toolkit, then by restart group (the
   ``reload_on_change`` values the test runs with), then by file, keeping their original order
   otherwise. Tests with no toolkit keep their order and run first. Parametrized tests are not
   changed; only where each case runs.
2. **Keep warm.** Opted-in files take their worker from a session-level pool. After each test the
   pool looks at the next one: a worker it will use stays, and every other one is released, so a
   toolkit's worker lives across files for as long as its tests run back to back. A held worker is
   only ever visible to tests in opted-in files, as before, so tests that expect a fresh process
   (the seed tests' non-persistent variant, say) still get one.

``--random-order`` shuffles instead, and ``--no-toolkit-order`` keeps collection order (the pool
still releases a worker as soon as the next test does not use it). Every decision is logged under
``proto_tools.tests.warm_workers``; ``PROTO_WARM_WORKERS_REPORT`` names a JSON file for a per-toolkit
summary of what was started, reused and released.
"""

from __future__ import annotations

import ast
import functools
import inspect
import json
import logging
import os
import re
import textwrap
import typing
from collections import Counter, defaultdict
from typing import Any

import pytest

from proto_tools.backends import REFERENCE

logger = logging.getLogger("proto_tools.tests.warm_workers")

PLUGIN_NAME = "warm_workers"

#: module ``__name__`` -> toolkits its ``make_persistent_fixture`` calls keep warm.
_MODULE_TOOLKITS: dict[str, list[str]] = defaultdict(list)


def register_module_toolkit(module_name: str, toolkit: str) -> None:
    """Record that ``module_name`` keeps ``toolkit`` warm (called by ``make_persistent_fixture``)."""
    if toolkit not in _MODULE_TOOLKITS[module_name]:
        _MODULE_TOOLKITS[module_name].append(toolkit)


# ── What a test runs ──────────────────────────────────────────────────────────


@functools.cache
def _registry() -> dict[str, Any]:
    from proto_tools.tools.tool_registry import ToolRegistry

    return {spec.key: spec for spec in ToolRegistry.list_all()}


def _toolkit_of_spec(spec: Any) -> str:
    return spec.source_file.parent.name


@functools.cache
def toolkit_names() -> frozenset[str]:
    """Every registered toolkit."""
    return frozenset(_toolkit_of_spec(s) for s in _registry().values())


@functools.cache
def _function_toolkits() -> dict[str, list[Any]]:
    """Tool function name (``run_esm2_score``) -> the specs it runs."""
    by_name: dict[str, list[Any]] = defaultdict(list)
    for spec in _registry().values():
        name = getattr(spec.function, "__name__", None)
        if name:
            by_name[name].append(spec)
    return by_name


def _toolkit_of_name(name: str) -> str | None:
    """The toolkit a tool key or toolkit name names, or None."""
    spec = _registry().get(name)
    if spec is not None:
        return _toolkit_of_spec(spec)
    return name if name in toolkit_names() else None


@functools.cache
def _source_names_and_literals(func: Any) -> tuple[frozenset[str], frozenset[str]]:
    """The bare names and string literals a test function's body uses."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return frozenset(), frozenset()
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    literals = {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
    return frozenset(names), frozenset(literals)


# Calls whose first argument names the toolkit a test runs: ``run_in_env("esm2", ...)``,
# ``ToolInstance.get("vina")``, ``ToolInstance.persist_tool("evo2")``, ``ToolInstance.dispatch(...)``,
# and masking's ``build_position_score_fn("esm2", ...)``.
_TOOLKIT_CALLS = frozenset({"run_in_env", "get", "persist_tool", "dispatch", "build_position_score_fn"})


@functools.cache
def _named_toolkits(func: Any) -> frozenset[str]:
    """Toolkits a test body names as the literal first argument of a ``_TOOLKIT_CALLS`` call."""
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(func)))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    found = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        first = node.args[0]
        if name in _TOOLKIT_CALLS and isinstance(first, ast.Constant) and isinstance(first.value, str):
            toolkit = _toolkit_of_name(first.value)
            if toolkit is not None:
                found.add(toolkit)
    return frozenset(found)


@functools.cache
def _module_toolkits(module: Any) -> frozenset[str]:
    """Toolkits a whole test file refers to: the tool functions it uses and the toolkits it names."""
    try:
        tree = ast.parse(inspect.getsource(module))
    except (OSError, TypeError, SyntaxError):
        return frozenset()
    names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    names |= {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    names |= {alias.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for alias in n.names}
    by_name = _function_toolkits()
    found = {_toolkit_of_spec(spec) for name in names for spec in by_name.get(name, ())}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not node.args:
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else getattr(node.func, "attr", None)
        first = node.args[0]
        if name in _TOOLKIT_CALLS and isinstance(first, ast.Constant) and isinstance(first.value, str):
            toolkit = _toolkit_of_name(first.value)
            if toolkit is not None:
                found.add(toolkit)
    return frozenset(found)


def _source_specs(item: pytest.Item) -> list[Any]:
    """Specs whose tool function the test body calls by name."""
    func = getattr(item, "function", None)
    if func is None:
        return []
    names, _ = _source_names_and_literals(func)
    by_name = _function_toolkits()
    return [spec for name in names for spec in by_name.get(name, ())]


def warm_eligible(item: pytest.Item) -> bool:
    """Whether the test's file opted into persistent workers."""
    module = getattr(item, "module", None)
    if module is None:
        return False
    return bool(_MODULE_TOOLKITS.get(module.__name__)) or bool(getattr(module, "WARM_WORKERS", False))


def _tool_keys_of_value(value: Any) -> frozenset[str]:
    """The tools a test parameter names: a ``ToolSpec``, a tool key, or a tool function (``run_fn``)."""
    from proto_tools.tools.tool_registry import ToolSpec

    if isinstance(value, ToolSpec):
        return frozenset({value.key})
    if isinstance(value, str):
        return frozenset({value}) if value in _registry() else frozenset()
    if callable(value) and not isinstance(value, type):
        return frozenset(spec.key for spec in _function_toolkits().get(getattr(value, "__name__", ""), ()))
    return frozenset()


def _marked_tool_keys(item: pytest.Item, name: str = "tests_tool") -> frozenset[str]:
    """The tools ``tests_tool`` (or ``benchmark``) markers name, at every level, by their registry keys.

    Raises:
        pytest.UsageError: If a marker names no tool, or one that is not registered.
    """
    from proto_tools.tools.tool_registry import ToolRegistry

    keys = set()
    for marker in item.iter_markers(name):
        if not marker.args:
            raise pytest.UsageError(f"{item.nodeid}: {name} needs at least one tool key")
        for key in marker.args:
            try:
                keys.add(ToolRegistry.get(key).key)
            except ValueError as exc:
                raise pytest.UsageError(f"{item.nodeid}: {name}: {exc}") from None
    return frozenset(keys)


def _param_tool_keys(item: pytest.Item) -> frozenset[str]:
    callspec = getattr(item, "callspec", None)
    if callspec is None:
        return frozenset()
    return frozenset().union(*(_tool_keys_of_value(value) for value in callspec.params.values()))


def tested_tool_keys(item: pytest.Item) -> frozenset[str]:
    """The tools a test tests, by registry key, or none when they cannot be told.

    In order: a ``tests_tool`` marker; a ``benchmark`` marker's tool; the ``ToolSpec``s, tool keys
    and tool functions among its parameters; the tool functions its body calls.
    """
    return _explicit_tool_keys(item) or frozenset(spec.key for spec in _source_specs(item))


def _explicit_tool_keys(item: pytest.Item) -> frozenset[str]:
    """The tools a test's markers or parameters name, in :func:`tested_tool_keys`'s order."""
    return _marked_tool_keys(item) or _marked_tool_keys(item, "benchmark") or _param_tool_keys(item)


def toolkit_of_key(key: str) -> str:
    """The toolkit a registered tool belongs to."""
    return _toolkit_of_spec(_registry()[key])


def _sole_toolkit(keys: frozenset[str], registered: set[str]) -> str | None:
    """The one toolkit ``keys`` belong to, narrowed to the file's warm toolkits when they span several."""
    toolkits = {toolkit_of_key(key) for key in keys}
    if len(toolkits) > 1 and registered:
        toolkits &= registered
    return toolkits.pop() if len(toolkits) == 1 else None


def toolkit_of(item: pytest.Item) -> str | None:
    """The toolkit a test runs, or None for a test that runs no tool worker.

    Taken from its tools first: the one toolkit of the tools :func:`tested_tool_keys` finds in a
    ``tests_tool`` or ``benchmark`` marker or its parameters, then in its body. Failing that, from what names a
    toolkit: a parameter named ``toolkit``, or a toolkit name in its case ID (``[esm2-single_pass]``); the
    toolkit its file keeps warm (when there is exactly one); the toolkits its body names
    (``run_in_env("x", ...)``, ``ToolInstance.get("x")``), when they are one; the one toolkit its
    whole file refers to, for a test that runs its tool through a helper or fixture. Everything
    after its parameters only for tests that opted into persistence, use a GPU, or are marked
    ``uses_env`` (they run a tool env), so CPU unit tests keep their order.
    """
    module = getattr(item, "module", None)
    registered = set(_MODULE_TOOLKITS.get(module.__name__, [])) if module is not None else set()
    toolkit = _sole_toolkit(_explicit_tool_keys(item), registered)
    if toolkit is not None:
        return toolkit
    callspec = getattr(item, "callspec", None)
    # Only a parameter named for it: "pdb" and "blast" name toolkits, but also formats a CPU test passes
    if callspec is not None and (value := callspec.params.get("toolkit")) in toolkit_names():
        return value
    runs_a_tool = any(item.get_closest_marker(name) is not None for name in ("uses_gpu", "uses_env"))
    if not (warm_eligible(item) or runs_a_tool):
        return None
    toolkit = _sole_toolkit(frozenset(spec.key for spec in _source_specs(item)), registered)
    if toolkit is not None:
        return toolkit
    if callspec is not None:
        named = {token for token in re.split(r"[-\[\]]", callspec.id) if token in toolkit_names()}
        if len(named) == 1:
            return named.pop()
    if len(registered) == 1:
        return next(iter(registered))
    func = getattr(item, "function", None)
    toolkits = set(_named_toolkits(func)) if func is not None else set()
    if registered:
        toolkits &= registered
    if not toolkits and module is not None:
        # The test runs its tool through a helper or fixture: use the file's, if it has only one.
        toolkits = set(_module_toolkits(module))
    return toolkits.pop() if len(toolkits) == 1 else None


# ── Which worker configuration it needs ──────────────────────────────────────


def _literal_choices(annotation: Any) -> tuple[Any, ...]:
    choices: list[Any] = []
    for arg in (annotation, *typing.get_args(annotation)):
        if typing.get_origin(arg) is typing.Literal:
            choices.extend(typing.get_args(arg))
    return tuple(choices)


def _field_default(info: Any) -> Any:
    from pydantic_core import PydanticUndefined

    return None if info.default is PydanticUndefined else info.default


@functools.cache
def _reload_choices(toolkit: str) -> dict[str, frozenset[Any]]:
    """``reload_on_change`` field -> its known values over every config in ``toolkit``.

    A ``Literal`` field's allowed values; for any other field, the defaults its tools declare
    (caliby's pack and sample checkpoints, say).
    """
    choices: dict[str, set[Any]] = defaultdict(set)
    for spec in _registry().values():
        if _toolkit_of_spec(spec) != toolkit:
            continue
        model = spec.config_model
        fields = model.reload_fields() if hasattr(model, "reload_fields") else None
        for name in fields or ():
            info = model.model_fields.get(name)
            if info is None:
                continue
            literal = _literal_choices(info.annotation)
            choices[name].update(literal or [v for v in [_field_default(info)] if isinstance(v, str)])
    return {name: frozenset(values) for name, values in choices.items()}


def _reload_defaults(spec: Any) -> dict[str, Any]:
    """The ``reload_on_change`` defaults of one tool's config."""
    model = spec.config_model
    fields = model.reload_fields() if hasattr(model, "reload_fields") else None
    defaults: dict[str, Any] = {}
    for name in fields or ():
        info = model.model_fields.get(name)
        if info is not None and (default := _field_default(info)) is not None:
            defaults[name] = default
    return defaults


def restart_group(item: pytest.Item, toolkit: str) -> tuple[tuple[str, str], ...]:
    """The ``reload_on_change`` values a test runs ``toolkit`` with, as far as collection can tell.

    A ``worker_config(field=value)`` marker wins. Otherwise: the file's ``worker_config_for(params)``
    hook, when it defines one; the defaults of the tools the test body calls; any parameter or
    string literal that is one of the field's allowed choices. Two tests in the same group can
    share a worker without a restart.
    """
    marker = item.get_closest_marker("worker_config")
    if marker is not None:
        return tuple(sorted((k, repr(v)) for k, v in marker.kwargs.items()))
    choices = _reload_choices(toolkit)
    values: dict[str, Any] = {}
    for spec in _source_specs(item):
        if _toolkit_of_spec(spec) == toolkit:
            values.update(_reload_defaults(spec))
    callspec = getattr(item, "callspec", None)
    params = dict(callspec.params) if callspec is not None else {}
    func = getattr(item, "function", None)
    literals = _source_names_and_literals(func)[1] if func is not None else frozenset()
    for field, allowed in choices.items():
        for candidate in [*params.values(), *sorted(literals)]:
            try:
                if candidate in allowed:
                    values[field] = candidate
                    break
            except TypeError:
                continue
    hook = getattr(getattr(item, "module", None), "worker_config_for", None)
    if callable(hook):
        values.update(hook(params))
    return tuple(sorted((k, repr(v)) for k, v in values.items()))


# ── Ordering ──────────────────────────────────────────────────────────────────


def order_items(items: list[pytest.Item]) -> None:
    """Sort tool tests by toolkit, backend, restart group and file; keep everything else first, in order."""
    from tests import _selection

    toolkit_rank: dict[str, int] = {}
    backend_rank: dict[tuple[str, str], int] = {}
    group_rank: dict[tuple[str, tuple], int] = {}
    module_rank: dict[str, int] = {}
    keyed = []
    for index, item in enumerate(items):
        module_rank.setdefault(item.nodeid.split("::", 1)[0], len(module_rank))
        toolkit = toolkit_of(item)
        if toolkit is None:
            keyed.append(((0, index), item))
            continue
        group = restart_group(item, toolkit)
        t = toolkit_rank.setdefault(toolkit, len(toolkit_rank))
        # Each backend's tests together, so one warm worker carries across them (tests/_selection.py)
        b = backend_rank.setdefault((toolkit, _selection.warm_backend(item) or ""), len(backend_rank))
        g = group_rank.setdefault((toolkit, group), len(group_rank))
        # Opted-in files first within a group, so their worker carries straight across them.
        opted = 0 if warm_eligible(item) else 1
        keyed.append(((1, t, b, g, opted, module_rank[item.nodeid.split("::", 1)[0]], index), item))
    keyed.sort(key=lambda pair: pair[0])
    items[:] = [item for _, item in keyed]
    logger.debug("ordered %d tests into %d toolkits, %d restart groups", len(items), len(toolkit_rank), len(group_rank))


# ── The pool ──────────────────────────────────────────────────────────────────


def worker_key(toolkit: str, backend: str = REFERENCE) -> str:
    """The cache key of ``toolkit``'s instance for ``backend``: the toolkit, or ``<toolkit>__<backend>``."""
    from proto_tools.utils.tool_instance import ToolInstance

    return ToolInstance._qualified_name(toolkit, backend)


def _warmable(toolkit: str, backend: str) -> bool:
    """Whether ``toolkit`` implements ``backend``, so a worker can be kept warm on it."""
    from tests import _selection

    return backend in _selection.toolkit_backends(toolkit)


class WarmWorkers:
    """Session-level persistent workers, kept while consecutive tests use them, one per toolkit and backend."""

    def __init__(self) -> None:
        self._held: dict[str, Any] = {}
        self.stats: dict[str, Counter] = defaultdict(Counter)

    def acquire(self, toolkit: str, nodeid: str, backend: str = REFERENCE) -> None:
        """Make sure ``toolkit`` has a cached persistent instance on ``backend`` for the coming test.

        Nothing, for a toolkit without ``backend``: a file can keep several toolkits warm, and a
        test runs only on its own tools' backends.
        """
        from proto_tools.utils.tool_instance import ToolInstance, _lookup_instance

        if not _warmable(toolkit, backend):
            return
        key = worker_key(toolkit, backend)
        held = self._held.get(key)
        cached = _lookup_instance(key)
        if held is not None and cached is held:
            self.stats[key]["reused"] += 1
            logger.info("warm workers: keeping %s warm for %s", key, nodeid)
            return
        if held is not None:
            # Something else stopped it (clear_all, a reset DeviceManager): start over.
            self.stats[key]["lost"] += 1
            logger.info("warm workers: %s was stopped outside the pool; starting it again", key)
        instance = ToolInstance.get(toolkit, backend=backend)
        self._held[key] = instance
        self.stats[key]["started"] += 1
        logger.info("warm workers: starting %s for %s", key, nodeid)

    def release(self, key: str, reason: str) -> None:
        from proto_tools.utils.tool_instance import ToolInstance, _lookup_instance

        instance = self._held.pop(key, None)
        if instance is None:
            return
        if _lookup_instance(key) is instance:
            ToolInstance.shutdown_instance(key)
        else:
            instance.shutdown()
        self.stats[key]["released"] += 1
        logger.info("warm workers: releasing %s (%s)", key, reason)

    def release_except(self, keep: set[str], next_nodeid: str | None) -> None:
        for key in list(self._held):
            if key in keep:
                continue
            reason = f"next test {next_nodeid} does not use it" if next_nodeid else "end of session"
            self.release(key, reason)

    def report(self) -> dict[str, dict[str, int]]:
        return {toolkit: dict(counter) for toolkit, counter in sorted(self.stats.items())}


def wanted_workers(item: pytest.Item | None) -> set[str]:
    """The workers the pool keeps for ``item``: its file's toolkits, and its own in a WARM_WORKERS file.

    Each on the backend ``item`` runs (``tests/_selection.py``), for the toolkits that implement it;
    none for a test that runs several.
    """
    from tests import _selection

    if item is None or not warm_eligible(item):
        return set()
    backend = _selection.warm_backend(item)
    if backend is None:
        return set()
    module = item.module
    wanted = set(_MODULE_TOOLKITS.get(module.__name__, ()))
    if getattr(module, "WARM_WORKERS", False):
        toolkit = toolkit_of(item)
        if toolkit is not None:
            wanted.add(toolkit)
    return {worker_key(toolkit, backend) for toolkit in wanted if _warmable(toolkit, backend)}


class WarmWorkersPlugin:
    """Orders the session and owns the pool; registered by ``tests/conftest.py``."""

    def __init__(self, config: pytest.Config) -> None:
        self.config = config
        self.pool = WarmWorkers()

    @pytest.hookimpl(trylast=True)
    def pytest_collection_modifyitems(self, config: pytest.Config, items: list[pytest.Item]) -> None:
        from tests import _gpu_shards

        _gpu_shards.select(config, items)  # --gpu-phase / --shard, before ordering what is left
        if config.getoption("--random-order") or config.getoption("--no-toolkit-order"):
            return
        order_items(items)

    @pytest.hookimpl(hookwrapper=True)
    def pytest_runtest_teardown(self, item: pytest.Item, nextitem: pytest.Item | None):
        yield
        self.pool.release_except(wanted_workers(nextitem), nextitem.nodeid if nextitem else None)

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        self.pool.release_except(set(), None)
        path = os.environ.get("PROTO_WARM_WORKERS_REPORT")
        if path:
            with open(path, "w") as fh:
                json.dump(self.pool.report(), fh, indent=2, sort_keys=True)


def pool(config: pytest.Config) -> WarmWorkers | None:
    plugin = config.pluginmanager.get_plugin(PLUGIN_NAME)
    return plugin.pool if plugin is not None else None
