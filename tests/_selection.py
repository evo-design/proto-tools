"""tests/_selection.py.

Select tests by the tools they test, ``pytest --tool KEY`` and ``--toolkit NAME``, and choose the
backend each runs on, ``--backend NAME`` or ``--backend all``.

Each test belongs to tools, a toolkit, or neither (:func:`tests._warm_workers.tested_tool_keys`
and :func:`tests._warm_workers.toolkit_of`). A test whose tools can be told belongs to them, and to
their toolkits. One whose tools cannot, but whose toolkit can (an env check through
``run_in_env("x", ...)``, say), belongs to that toolkit only.

- ``--tool KEY`` keeps the tests of tool KEY. ``--toolkit NAME`` keeps the tests of NAME's tools
  and the tests that belong to NAME only. Both repeat, and together they keep either.
- A run without ``--backend`` leaves each call's backend unset, so it resolves as it does for
  users. ``--backend NAME`` is a filter. It keeps the tests that run a tool env (``uses_env``) of a
  tool implementing NAME (for a test that belongs to a toolkit only, of a toolkit with a tool
  implementing NAME), and the tests whose ``pins_backend`` marker lists NAME, and runs each once
  with ``PROTO_BACKEND=NAME`` and ``PROTO_BACKEND_STRICT=1``. ``--backend all`` names every backend
  rather than narrowing to one, so it does not narrow selection either: it keeps those tests and the
  tests that run no tool env, runs an unmarked env test once per backend, as copies whose ID ends in
  the backend, and runs a ``pins_backend`` test or a test with no tool env once.
- Benchmark mode (``--benchmark``, ``--benchmark-report``, ``--benchmark-app``) runs every backend
  by default, as ``--backend all`` does. ``--backend NAME`` narrows it as usual. Under
  ``--use-modal`` it runs each once, on the deployment: without ``--backend`` on whichever backend
  the deployment resolves, with it on that backend, which reaches the container through
  ``PROTO_BACKEND``. Refreshing a deployment's benchmarks on every backend it serves therefore
  needs ``--backend all``.

A guard, installed for each kept test, checks the calls it makes:

- Under ``--backend``, a config call or ``ToolInstance`` of one of the test's own toolkits must use
  a backend the test allows: the selected one, or those its ``pins_backend`` lists. Another fails
  the test, asking for the marker. A tool of those toolkits without the backend skips a test that
  belongs to its toolkit only; in a test of several tools it runs as usual beside the others.
  Nested calls into other toolkits (an MSA search a structure predictor runs, say) resolve as
  usual. For a test whose toolkits cannot be told, every toolkit implementing the backend counts.
- Without it, a ``uses_env`` test whose config of its own toolkits pins a backend other than
  ``reference`` must list it in ``pins_backend``.

``conftest.py`` calls :func:`select` from ``pytest_collection_modifyitems`` and :func:`install_guard`
from an autouse fixture.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, replace
from typing import Any

import pytest

from proto_tools.backends import (
    BACKEND_ENV_VAR,
    BACKEND_STRICT_ENV_VAR,
    REFERENCE,
    backend_names,
    canonical_backend,
    get_backend,
)

#: ``--backend`` value that runs every backend a toolkit implements.
ALL = "all"


@dataclass(frozen=True)
class BackendRun:
    """How one collected test runs its backend.

    Attributes:
        runs (str | None): The backend ``PROTO_BACKEND`` names for the test, or None to leave it unset.
        allowed (frozenset[str]): The backends the test may run, as the guard checks.
        suffix (str | None): The backend an ``--backend all`` copy's ID ends in, or None.
    """

    runs: str | None
    allowed: frozenset[str]
    suffix: str | None = None


BACKEND_RUN = pytest.StashKey[BackendRun]()
#: The toolkits a kept test tests, whose calls the guard checks; empty when they cannot be told.
TOOLKITS = pytest.StashKey[frozenset[str]]()
#: Whether a kept test's tools were found (its tool tier), rather than only its toolkit.
TOOL_TIER = pytest.StashKey[bool]()


def requested_backend(config: pytest.Config) -> str | None:
    """Return the canonical backend ``--backend`` names, ``"all"``, or None without it.

    Raises:
        pytest.UsageError: If it names no registered backend.
    """
    value = config.getoption("--backend")
    if value is None:
        return None
    if value.strip() == ALL:
        return ALL
    return _registered(value, "--backend")


def benchmark_mode(config: pytest.Config) -> bool:
    """Whether the run selects ``@pytest.mark.benchmark`` tests only."""
    return bool(
        config.getoption("--benchmark") or config.getoption("--benchmark-report") or config.getoption("--benchmark-app")
    )


def run_backend(config: pytest.Config) -> str | None:
    """Return the backend env tests run on: ``--backend``'s, else ``"all"`` for a local benchmark run."""
    requested = requested_backend(config)
    if requested is None and benchmark_mode(config) and not config.getoption("--use-modal"):
        return ALL
    return requested


def _registered(value: str, source: str) -> str:
    """Return the canonical name of a registered backend, or raise a usage error naming ``source``."""
    name = canonical_backend(value.strip())
    try:
        get_backend(name)
    except ValueError as exc:
        raise pytest.UsageError(f"{source}: {exc}") from None
    return name


def pins_of(item: pytest.Item) -> frozenset[str]:
    """Return the backends a test's ``pins_backend`` markers list, at every level, or none without one.

    Raises:
        pytest.UsageError: If a marker names no backend, or one that is not registered.
    """
    names = set()
    for marker in item.iter_markers("pins_backend"):
        if not marker.args:
            raise pytest.UsageError(f"{item.nodeid}: pins_backend needs at least one backend")
        names.update(marker.args)
    return frozenset(_registered(name, f"{item.nodeid}: pins_backend") for name in names)


def requested_tools(config: pytest.Config) -> frozenset[str] | None:
    """Return the tool keys ``--tool`` names, or None without it.

    Raises:
        pytest.UsageError: If one names no registered tool.
    """
    from proto_tools.tools.tool_registry import ToolRegistry

    values = config.getoption("--tool")
    if not values:
        return None
    keys = set()
    for value in values:
        try:
            keys.add(ToolRegistry.get(value.strip()).key)
        except ValueError as exc:
            raise pytest.UsageError(f"--tool: {exc}") from None
    return frozenset(keys)


def requested_toolkits(config: pytest.Config) -> frozenset[str] | None:
    """Return the toolkits ``--toolkit`` names, or None without it.

    Raises:
        pytest.UsageError: If one names no toolkit.
    """
    from tests import _warm_workers

    values = config.getoption("--toolkit")
    if not values:
        return None
    names = frozenset(value.strip() for value in values)
    if unknown := sorted(names - _warm_workers.toolkit_names()):
        raise pytest.UsageError(f"--toolkit: no toolkit named {', '.join(map(repr, unknown))}")
    return names


def belongs(item: pytest.Item, tools: frozenset[str] | None, toolkits: frozenset[str] | None) -> bool:
    """Whether ``item`` is a test of one of ``tools`` or ``toolkits``, as the module docstring says."""
    from tests import _warm_workers

    keys = _warm_workers.tested_tool_keys(item)
    if keys:
        return bool(tools and keys & tools) or bool(
            toolkits and {_warm_workers.toolkit_of_key(key) for key in keys} & toolkits
        )
    return bool(toolkits) and _warm_workers.toolkit_of(item) in toolkits


def tool_backends(keys: frozenset[str]) -> tuple[str, ...]:
    """Return the backends any of the tools ``keys`` implements, ``reference`` first."""
    from proto_tools.tools.tool_registry import ToolRegistry

    found = {name for key in keys for name in ToolRegistry.get(key).config_model.supported_backend_devices}
    return tuple(name for name in backend_names() if name in found)


def toolkit_backends(toolkit: str) -> tuple[str, ...]:
    """Return the backends ``toolkit``'s tools implement, ``reference`` first, read from their tables now."""
    found = {
        name for spec in _specs_by_toolkit().get(toolkit, ()) for name in spec.config_model.supported_backend_devices
    }
    return tuple(name for name in backend_names() if name in found)


@functools.cache
def _specs_by_toolkit() -> dict[str, tuple[Any, ...]]:
    """Return the registered tool specs of each toolkit; which tools a toolkit has is fixed once they import."""
    from proto_tools.tools.tool_registry import ToolRegistry

    index: dict[str, list[Any]] = {}
    for spec in ToolRegistry.list_all():
        index.setdefault(spec.source_file.parent.name, []).append(spec)
    return {toolkit: tuple(specs) for toolkit, specs in index.items()}


def backend_runs(item: pytest.Item, requested: str | None) -> list[BackendRun]:
    """Return how ``item`` runs: no entry deselects it, one keeps it, several copy it.

    Without ``--backend`` (``requested`` None) a ``uses_env`` test gets one entry for the guard and
    any other test none, and nothing is deselected.

    Raises:
        pytest.UsageError: If a test that runs no tool env carries ``pins_backend``.
    """
    from tests import _warm_workers

    if item.get_closest_marker("uses_env") is None:
        if next(item.iter_markers("pins_backend"), None) is not None:
            raise pytest.UsageError(
                f"{item.nodeid}: pins_backend marks a test that runs a tool env; mark it uses_env too"
            )
        return []
    pins = pins_of(item)
    if requested is None:
        return [BackendRun(None, pins)]
    if pins:
        if requested == ALL:
            return [BackendRun(next(iter(pins)) if len(pins) == 1 else None, pins)]
        return [BackendRun(requested, pins)] if requested in pins else []
    keys = _warm_workers.tested_tool_keys(item)
    if keys:
        backends = tool_backends(keys)
    else:
        toolkit = _warm_workers.toolkit_of(item)
        backends = toolkit_backends(toolkit) if toolkit is not None else (REFERENCE,)
    if requested != ALL:
        return [BackendRun(requested, frozenset({requested}))] if requested in backends else []
    if len(backends) == 1:
        return [BackendRun(backends[0], frozenset(backends))]
    return [BackendRun(name, frozenset({name}), suffix=name) for name in backends]


def own_toolkits(item: pytest.Item) -> frozenset[str]:
    """Return the toolkits ``item`` tests: its tools', else its own toolkit, else none."""
    from tests import _warm_workers

    if keys := _warm_workers.tested_tool_keys(item):
        return frozenset(_warm_workers.toolkit_of_key(key) for key in keys)
    toolkit = _warm_workers.toolkit_of(item)
    return frozenset({toolkit}) if toolkit is not None else frozenset()


def _empty_callspec() -> Any:
    """Return the callspec of an unparametrized test, under its name in this pytest version."""
    from _pytest import python

    return (getattr(python, "CallSpec", None) or python.CallSpec2)()


def _copy(item: pytest.Function, suffix: str) -> pytest.Function:
    """Return a copy of ``item`` whose ID ends in ``suffix``, with the markers it has gained."""
    # pytest 9.2 builds the node ID from the callspec's IDs, not from ``name``
    spec = getattr(item, "callspec", None) or _empty_callspec()
    spec = replace(spec, _idlist=[*spec._idlist, suffix])
    copy = pytest.Function.from_parent(
        item.parent,
        name=f"{item.originalname}[{spec.id}]",
        callspec=spec,
        callobj=item.obj,
        fixtureinfo=item._fixtureinfo,
        originalname=item.originalname,
    )
    for marker in item.own_markers:
        if marker not in copy.own_markers:
            copy.own_markers.append(marker)
            copy.keywords[marker.name] = marker
    return copy


def select(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Keep the tests of ``--tool``/``--toolkit``, then deselect, copy and record each one's :class:`BackendRun`."""
    from tests import _warm_workers

    tools, toolkits = requested_tools(config), requested_toolkits(config)
    explicit, requested = requested_backend(config), run_backend(config)
    kept: list[pytest.Item] = []
    dropped: list[pytest.Item] = []
    for item in items:
        if (tools or toolkits) and not belongs(item, tools, toolkits):
            dropped.append(item)
            continue
        runs = backend_runs(item, requested)
        if not runs:
            (dropped if explicit not in (None, ALL) else kept).append(item)
            continue
        own, tool_tier = own_toolkits(item), bool(_warm_workers.tested_tool_keys(item))
        for run in runs:
            target = _copy(item, run.suffix) if run.suffix is not None else item
            target.stash[BACKEND_RUN] = run
            target.stash[TOOLKITS] = own
            target.stash[TOOL_TIER] = tool_tier
            kept.append(target)
    items[:] = kept
    if dropped:
        config.hook.pytest_deselected(items=dropped)


def warm_backend(item: pytest.Item | None) -> str | None:
    """Return the backend a warm worker for ``item`` runs, or None when it runs several.

    ``reference`` for a test with no backend recorded, as before ``--backend`` existed.
    """
    if item is None:
        return REFERENCE
    run = item.stash.get(BACKEND_RUN, None)
    if run is None:
        return REFERENCE
    if run.runs is not None:
        return run.runs
    if len(run.allowed) == 1:
        return next(iter(run.allowed))
    return None if run.allowed else REFERENCE


def _toolkit_of_config(config: Any) -> str | None:
    """Return the toolkit of a config's tool, or None for a config not registered to a tool."""
    from proto_tools.tools.tool_registry import ToolRegistry
    from tests import _warm_workers

    spec = ToolRegistry._registry.get(type(config).tool_key)
    return _warm_workers._toolkit_of_spec(spec) if spec is not None else None


def install_guard(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Set the test's backend and check the backends its calls use, as the module docstring says."""
    from proto_tools.utils.base_config import BaseConfig
    from proto_tools.utils.tool_instance import ToolInstance

    run = request.node.stash.get(BACKEND_RUN, None)
    if run is None:
        return
    nodeid = request.node.nodeid
    selected = run_backend(request.config) is not None
    if run.runs is not None:
        monkeypatch.setenv(BACKEND_ENV_VAR, run.runs)
        monkeypatch.setenv(BACKEND_STRICT_ENV_VAR, "1")
    elif selected:
        # A test choosing its own backends resolves its unset calls as usual, whatever the shell exports
        monkeypatch.delenv(BACKEND_ENV_VAR, raising=False)
        monkeypatch.delenv(BACKEND_STRICT_ENV_VAR, raising=False)

    own = request.node.stash.get(TOOLKITS, frozenset())
    tool_tier = request.node.stash.get(TOOL_TIER, False)
    # Backends a toolkit's tools resolved to as usual, beside the test's own (see below), so their workers run
    usual: dict[str, set[str]] = {}

    def checked(toolkit: str | None) -> bool:
        """Whether calls into ``toolkit`` are this test's to check: its own toolkits', not nested calls'."""
        if toolkit is None:
            return False
        if own:
            return toolkit in own
        return any(name in toolkit_backends(toolkit) for name in run.allowed)

    def refuse(backend: str, toolkit: str | None = None) -> None:
        if backend not in run.allowed and backend not in usual.get(toolkit or "", ()):
            listed = ", ".join(repr(name) for name in sorted({*run.allowed, backend}))
            pytest.fail(
                f"{nodeid} runs backend {backend!r}, which it may not here; if it pins it, mark it "
                f"@pytest.mark.pins_backend({listed})",
                pytrace=False,
            )

    resolve_execution = BaseConfig.resolve_execution

    def guarded_resolve_execution(self: Any, *args: Any, **kwargs: Any) -> Any:
        if not selected:
            if self.backend not in (None, REFERENCE) and (not own or _toolkit_of_config(self) in own):
                refuse(self.backend)
            return resolve_execution(self, *args, **kwargs)
        toolkit = _toolkit_of_config(self)
        if not checked(toolkit):
            return resolve_execution(self, *args, **kwargs)
        if self.backend is None and run.runs is not None and run.runs not in self.supported_backend_devices:
            if not tool_tier:
                pytest.skip(f"{type(self).tool_key} does not implement backend {run.runs!r}")
            # A test of several tools runs the backend on those that have it, and this one as usual
            execution = resolve_execution(self, *args, **kwargs)
            usual.setdefault(toolkit or "", set()).add(execution.backend)
            return execution
        if self.backend is not None:
            refuse(self.backend)
        execution = resolve_execution(self, *args, **kwargs)
        refuse(execution.backend)
        return execution

    monkeypatch.setattr(BaseConfig, "resolve_execution", guarded_resolve_execution)
    if not selected:
        return

    env_backend = BaseConfig._env_backend

    def guarded_env_backend(self: Any) -> str | None:
        # PROTO_BACKEND is the test's: a nested call, or a tested tool without the backend, resolves as usual
        if not checked(_toolkit_of_config(self)) or run.runs not in self.supported_backend_devices:
            return None
        return env_backend(self)

    monkeypatch.setattr(BaseConfig, "_env_backend", guarded_env_backend)

    resolve_backend_name = ToolInstance._resolve_backend_name

    def guarded_resolve_backend_name(cls: Any, toolkit: str, backend: str) -> str:
        # Every path naming a worker's backend passes here before the cache: get, persist_tool, __init__
        resolved = resolve_backend_name(toolkit, backend)  # an unknown name raises its own error first
        normalized = ToolInstance._normalize_toolkit(toolkit)
        if checked(normalized):
            refuse(resolved, normalized)
        return resolved

    monkeypatch.setattr(ToolInstance, "_resolve_backend_name", classmethod(guarded_resolve_backend_name))
