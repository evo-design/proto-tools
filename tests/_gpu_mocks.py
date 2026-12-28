"""tests/_gpu_mocks.py.

The ``fake_gpus`` marker and ``install_fake_gpus``, which fake this machine's NVIDIA GPUs on every host.
"""

from __future__ import annotations

from collections.abc import Callable
from unittest.mock import MagicMock

import pytest

# ``@fake_gpus(2)`` runs a test on a fake machine with 2 NVIDIA GPUs; keyword arguments are those of
# ``install_fake_gpus``. ``pytestmark = fake_gpus(8)`` covers a module. ``set_fake_gpus`` changes it mid-test.
fake_gpus = pytest.mark.fake_gpus


def fake_inventory(count: int) -> list[tuple[int, str]]:
    """Return ``count`` GPUs as nvidia-smi lists them: ``(index, uuid)``."""
    return [(index, f"GPU-fake{index}") for index in range(count)]


def install_fake_gpus(
    monkeypatch: pytest.MonkeyPatch,
    cuda: int | Callable[[], int] | None = 0,
    *,
    nvidia_smi: bool | None = None,
    cuda_visible_devices: str | None = None,
    exclusive: bool = False,
) -> MagicMock:
    """Make every device utility see one machine with ``cuda`` NVIDIA GPUs, whatever the host has.

    The GPU inventory is faked, so counting, ``CUDA_VISIBLE_DEVICES`` filtering, pinning and ToolPool
    all run their real code against it. Every change goes through ``monkeypatch``, so it unwinds with
    the test's own edits, in reverse order, at teardown. A later call replaces the machine.

    Args:
        monkeypatch (pytest.MonkeyPatch): The test's monkeypatch.
        cuda (int | Callable[[], int] | None): GPUs on the machine, or a function returning the count on
            each query (to fake a driver that reports none at first). None means neither nvidia-smi nor
            the driver answers, so there is no GPU inventory at all.
        nvidia_smi (bool | None): Whether nvidia-smi counts as installed, for the cold-start retry.
            None means installed exactly when ``cuda`` is a function or positive.
        cuda_visible_devices (str | None): The ``CUDA_VISIBLE_DEVICES`` to run under; None unsets it.
        exclusive (bool): Whether the GPUs are in Exclusive_Process compute mode.

    Returns:
        MagicMock: The inventory mock, for asserting how often detection ran.
    """
    smi = nvidia_smi if nvidia_smi is not None else (callable(cuda) or (cuda or 0) > 0)

    def listing() -> list[tuple[int, str]] | None:
        count = cuda() if callable(cuda) else cuda
        return None if count is None else fake_inventory(count)

    inventory = MagicMock(side_effect=listing)
    if cuda_visible_devices is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cuda_visible_devices)
    monkeypatch.setattr("proto_tools.utils.device._cuda_inventory", inventory)
    monkeypatch.setattr("proto_tools.utils.device._WARNED_CUDA_VISIBLE", set())
    monkeypatch.setattr("proto_tools.utils.device._LIBCUDA_INVENTORY", {})
    # The fake GPUs answer only through the inventory, so nvidia-smi queries and the driver version file return nothing
    monkeypatch.setattr("proto_tools.utils.device._run_nvidia_smi_query", MagicMock(return_value=None))
    monkeypatch.setattr("proto_tools.utils.system_info._NVIDIA_DRIVER_VERSION_FILES", ())
    # device_manager binds these by name at import; every other caller reads them from device
    for module in ("proto_tools.utils.device", "proto_tools.utils.device_manager"):
        monkeypatch.setattr(f"{module}.nvidia_smi_present", MagicMock(return_value=smi))
        monkeypatch.setattr(f"{module}.is_exclusive_process_mode", MagicMock(return_value=exclusive))
    return inventory
