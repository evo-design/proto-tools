"""Standalone inference script for the mock MPS tools.

Runs a tiny PyTorch model on each device the call names (cpu, cuda or mps), so the tests see where
a resolved device actually lands. It loads in well under a second.
"""

import json
import sys
from typing import Any

import torch
import torch.nn as nn

# Import standalone helpers (published on PYTHONPATH)
from standalone_helpers import get_logger, get_pytorch_memory_stats, move_model_to_device, set_torch_seed

logger = get_logger(__name__)


class TinyModel(nn.Module):  # type: ignore[misc]
    """Minimal PyTorch model holding a buffer of ``memory_mb`` megabytes."""

    def __init__(self, hidden_size: int = 128, memory_mb: int = 64):
        """Initialize TinyModel."""
        super().__init__()
        self.fc1 = nn.Linear(4, hidden_size)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, 4)
        self.register_buffer("_memory_buffer", torch.zeros((memory_mb * 1024 * 1024) // 4))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the forward pass."""
        return self.fc2(self.relu(self.fc1(x)))


def _torch_devices(device: str) -> list[torch.device]:
    """Return the torch devices a resolved device string names, e.g. ``"cuda:0,cuda:1"``."""
    return [torch.device(part.strip()) for part in device.split(",")]


class MockMPSToolModel:
    """One tiny model per device the call names."""

    def __init__(self, hidden_size: int, memory_mb: int, device: str):
        """Initialize MockMPSToolModel."""
        self.devices = _torch_devices(device)
        self.models = [TinyModel(hidden_size, memory_mb).to(target) for target in self.devices]
        logger.info("Loaded TinyModel on %s (hidden_size=%d, memory_mb=%d)", device, hidden_size, memory_mb)

    def run(self, data: list[float]) -> dict[str, Any]:
        """Run every model on one data item and report the devices used."""
        outputs = []
        with torch.no_grad():
            for model, target in zip(self.models, self.devices, strict=True):
                outputs.append(model(torch.tensor(data, dtype=torch.float32, device=target)).cpu())
        return {"result": outputs[0].tolist(), "device_used": ",".join(str(target) for target in self.devices)}

    def to_device(self, device: str) -> None:
        """Move each model to the matching device the new device string names, or all of them to a single one."""
        targets = _torch_devices(device)
        if len(targets) == 1:
            targets *= len(self.models)
        self.models = [
            move_model_to_device(model, str(old), str(new))
            for model, old, new in zip(self.models, self.devices, targets, strict=True)
        ]
        self.devices = targets
        logger.info("Moved TinyModel to %s", device)


_model: MockMPSToolModel | None = None


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    global _model
    set_torch_seed(input_dict["seed"])
    if _model is None:
        _model = MockMPSToolModel(input_dict["hidden_size"], input_dict["memory_mb"], input_dict["device"])
    return {"results": [_model.run(item) for item in input_dict["data_items"]]}


def to_device(device: str) -> dict[str, Any]:
    """Move the model to the specified device (called by DeviceManager)."""
    if _model is None:
        return {"success": True, "device": device, "note": "model not loaded yet"}
    _model.to_device(device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Get memory statistics of the first device (called by DeviceManager)."""
    if _model is None:
        return {"available": False, "framework": "pytorch", "reason": "Model not loaded"}
    return get_pytorch_memory_stats(str(_model.devices[0]))  # type: ignore[no-any-return]


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("mock_mps_tool: usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
