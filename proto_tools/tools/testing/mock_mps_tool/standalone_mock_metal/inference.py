"""Standalone worker of the ``mock_metal`` backend of the mock MPS tools.

A pure-Python stand-in for a native Metal engine, run in its own small environment. It doubles each
value instead of running the reference worker's model, so tests can tell the two apart.
"""

import json
import sys
from typing import Any

# Import standalone helpers (published on PYTHONPATH)
from standalone_helpers import get_logger

logger = get_logger(__name__)


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for both persistent-worker and one-shot execution."""
    device = input_dict["device"]
    return {
        "results": [
            {"result": [2.0 * value for value in item], "device_used": device} for item in input_dict["data_items"]
        ]
    }


def to_device(device: str) -> dict[str, Any]:
    """Accept a move to the specified device, which a pure-Python engine needs no work for (called by DeviceManager)."""
    logger.info("Moved the mock Metal engine to %s", device)
    return {"success": True, "device": device}


def get_memory_stats() -> dict[str, Any]:
    """Report that the mock engine allocates no accelerator memory (called by DeviceManager)."""
    return {"available": False, "framework": "mock_metal", "reason": "The mock engine holds no tensors"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("mock_mps_tool (mock_metal): usage: python inference.py <input_json_path> <output_json_path>")

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    result = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(result, f)
