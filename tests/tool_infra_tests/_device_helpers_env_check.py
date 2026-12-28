"""Check the worker device helpers' kind dispatch inside a torch tool env; run by test_standalone_helpers.

Prints DEVICE_HELPERS_OK after the checks every host can run, and MPS_HELPERS_OK after the Apple GPU
checks, which run when the run was leased ``mps`` (``RUN_IN_ENV_DEVICE``).
"""

import os

import torch
from standalone_helpers import empty_cache, get_pytorch_memory_stats, move_model_to_device, set_torch_seed
from standalone_helpers.device import _move_unregistered_tensors

# The Apple GPU's stats carry no peak, and a host without it says so
stats = get_pytorch_memory_stats("mps:0")
if torch.backends.mps.is_available():
    assert stats["available"] and "max_allocated_bytes" not in stats, stats
else:
    assert stats == {"available": False, "framework": "pytorch", "reason": "MPS not available"}, stats
for kind in ("cpu", "cuda", "mps"):
    empty_cache(kind)  # each kind frees only what this host has
set_torch_seed(3)
print("DEVICE_HELPERS_OK")

if os.environ.get("RUN_IN_ENV_DEVICE") == "mps:0":
    assert torch.backends.mps.is_available()
    assert stats["allocated_bytes"] >= 0 and stats["reserved_bytes"] >= 0, stats

    set_torch_seed(7)
    first = torch.rand(4, device="mps").cpu()
    set_torch_seed(7)
    assert torch.equal(first, torch.rand(4, device="mps").cpu())

    model = torch.nn.Linear(4, 4).to("mps")
    model.cached = torch.ones(2, device="mps")  # a plain attribute, which Module.to skips
    model = move_model_to_device(model, "mps:0", "cpu")
    assert model.weight.device.type == "cpu" and model.cached.device.type == "cpu"
    model = move_model_to_device(model, "cpu", "mps")  # an offloaded attribute comes back with the model
    assert model.weight.device.type == "mps" and model.cached.device == torch.device("mps", 0)
    assert _move_unregistered_tensors(model, "mps") == 0  # bare "mps" is the device it is already on
    empty_cache("mps:0")
    print("MPS_HELPERS_OK")
