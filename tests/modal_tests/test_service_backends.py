"""Every deployment must serve each backend its tools declare, not just ``reference``.

A container builds its tool environments at image build and keeps a worker open per
``(toolkit, backend)``. A service that warms and persists only ``reference`` still accepts a call
on another backend, and then either refuses it or tries to build that backend's environment inside
the request — a timeout that repeats on every cold container.
"""

from __future__ import annotations

from pathlib import Path

from tests.modal_tests.helpers import REPO


def _toolkits_by_service() -> dict[str, set[str]]:
    """Return ``{service class: toolkits whose tools it serves}``, worker-backed toolkits only.

    A tool that runs in the service process has no worker to persist and no environment to warm,
    so it has nothing to hold per backend.
    """
    from proto_tools.modal.registry import get_registry, import_all_services
    from proto_tools.tools import ToolRegistry

    import_all_services()
    by_service: dict[str, set[str]] = {}
    for tool_key, (service, _method) in get_registry().items():
        spec = ToolRegistry.get(tool_key)
        if spec.has_standalone_env:
            by_service.setdefault(service, set()).add(spec.source_file.parent.name)
    return by_service


def test_a_service_persists_and_warms_every_backend_it_can_serve() -> None:
    """A multi-backend toolkit needs a worker and a warmup per backend its container can run."""
    from proto_tools.modal.manifest import SERVICE_TO_MODULE
    from proto_tools.modal.utils import container_backends

    missing: list[str] = []
    for service, toolkits in sorted(_toolkits_by_service().items()):
        module = SERVICE_TO_MODULE.get(service)
        if module is None:
            continue
        source = Path(REPO, *module.split(".")).with_suffix(".py").read_text()
        for toolkit in sorted(toolkits):
            backends = container_backends(service, toolkit)
            if len(backends) < 2:
                continue
            call = f'("{service}", "{toolkit}")'
            if f"persist_backends{call}" not in source:
                missing.append(f"{service}: setup should call persist_backends{call} — serves {backends}")
            if f"container_backends{call}" not in source:
                missing.append(f"{service}: _warmup should run once per container_backends{call} — serves {backends}")
    assert not missing, "deployments that would serve only some of their backends:\n  " + "\n  ".join(missing)
