"""Smoke tests that run each deployed tool's canonical example input."""

import time
import traceback

import modal

from proto_tools.modal.manifest import APP_BUCKETS, physical_device_for_service
from proto_tools.utils.base_config import BaseConfig


def _tool_keys_for_service(service_class: str) -> dict[str, str]:
    """Return ``{tool_key: method_name}`` registered by ``service_class``."""
    from proto_tools.modal.registry import get_registry, import_all_services

    import_all_services()
    return {key: method for key, (cls_name, method) in get_registry().items() if cls_name == service_class}


def backends_for_tool(service_class: str, tool_key: str) -> list[str]:
    """Return the backends of ``tool_key`` the service's container can run, ``reference`` first.

    Keyed on the tool rather than its toolkit, because a toolkit can implement a backend for some
    of its tools and not others, and a smoke run should only ask for what the tool declares.

    Args:
        service_class (str): Service class name, as the deployment manifest names it.
        tool_key (str): Registry key of the tool.

    Returns:
        list[str]: Backend names to smoke this tool on.
    """
    from proto_tools.backends import REFERENCE, backend_names
    from proto_tools.tools import ToolRegistry

    device = physical_device_for_service(service_class)
    table = getattr(ToolRegistry.get(tool_key).config_model, "supported_backend_devices", {})
    runnable = {REFERENCE} | {name for name, kinds in table.items() if device in kinds}
    return [name for name in backend_names() if name in runnable]


def run_tool(service_class: str, tool_key: str, method_name: str, backend: str) -> tuple[bool, str]:
    """Run one tool's example input against its deployed service, on one backend.

    Args:
        service_class (str): Service class name, as the deployment manifest names it.
        tool_key (str): Registry key of the tool.
        method_name (str): Service method serving ``tool_key``.
        backend (str): Backend to run on. The deployment holds a warm worker for each backend
            :func:`backends_for_tool` reports, so this never builds an environment in-request.

    Returns:
        tuple[bool, str]: ``(passed, detail)``. ``detail`` is a short status
            note — timing on success, the failure reason otherwise.
    """
    from proto_tools.modal.manifest import get_app_name_for_service
    from proto_tools.tools import ToolRegistry

    example = ToolRegistry.get_example_input(tool_key)
    if example is None:
        return True, "skipped — no example_input declared"

    config_model = ToolRegistry.get(tool_key).config_model
    if not issubclass(config_model, BaseConfig):
        return False, f"config model is {config_model.__name__}, not a BaseConfig"
    # Use the minimal config to supply required values, such as miranda's microRNA queries,
    # and keep the smoke test from paying for a full design run.
    config = config_model.minimal()
    config.device = physical_device_for_service(service_class)
    config.backend = backend

    # Resolve the deployed method and time the example call.
    app_name = get_app_name_for_service(service_class)
    started = time.perf_counter()
    Service = modal.Cls.from_name(app_name, service_class)
    method = getattr(Service(), method_name)
    result = method.remote(
        input_dict=example.model_dump(mode="json"),
        config_dict=config.model_dump(mode="json"),
    )
    elapsed = time.perf_counter() - started

    # Check the returned payload as well as whether the remote call raised.
    if not isinstance(result, dict):
        return False, f"expected a dict result, got {type(result).__name__}"
    if result.get("success") is False:
        return False, f"tool reported failure: {result.get('errors')}"
    return True, f"{elapsed:.1f}s"


def smoke_app(app_name: str) -> tuple[int, int]:
    """Run every tool registered to ``app_name``, on every backend it serves. Returns ``(passed, failed)``."""
    passed = failed = 0
    for service_class in APP_BUCKETS[app_name]:
        tools = _tool_keys_for_service(service_class)
        if not tools:
            print(f"  ⚠️  {service_class}: no registered tools (license-gated or unregistered)")
            continue
        for tool_key, method_name in sorted(tools.items()):
            for backend in backends_for_tool(service_class, tool_key):
                label = f"{tool_key} [{backend}]"
                try:
                    ok, detail = run_tool(service_class, tool_key, method_name, backend)
                except Exception:
                    print(f"  ❌ {label}")
                    traceback.print_exc()
                    failed += 1
                    continue
                if ok:
                    print(f"  ✅ {label} ({detail})")
                    passed += 1
                else:
                    print(f"  ❌ {label} — {detail}")
                    failed += 1
    return passed, failed
