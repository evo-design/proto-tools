"""tests/tool_infra_tests/test_device.py.

Tests for device string parsing, gpu resolution, and CUDA_VISIBLE_DEVICES generation.
"""

import logging
import os
import subprocess

import pytest

from proto_tools.utils import device
from proto_tools.utils.device import (
    determine_visible_devices,
    number_of_visible_gpus,
    parse_device_string,
    resolve_device,
)
from tests._gpu_mocks import fake_gpus, fake_inventory, install_fake_gpus

# Every test runs on the same fake 8-GPU machine, so CUDA_VISIBLE_DEVICES checks are hermetic
pytestmark = fake_gpus(8)

_HOST_GPUS = fake_inventory(8)
_REAL_CUDA_INVENTORY = device._cuda_inventory


@pytest.mark.parametrize(
    ("text", "kind", "devices", "count"),
    [
        ("cpu", "cpu", ["cpu"], 1),
        ("modal", "modal", ["modal"], 1),
        *[
            row
            for x in ("cuda", "gpu")
            for row in (
                (x, x, None, 1),
                (f"{x}x3", x, None, 3),
                (f"{x}:2", x, [f"{x}:2"], 1),
                (f"{x}:0,1", x, [f"{x}:0", f"{x}:1"], 2),
                (f"{x}:1,{x}:3", x, [f"{x}:1", f"{x}:3"], 2),
            )
        ],
        ("  gpux2  ", "gpu", None, 2),
        (" gpu:0, 1 ", "gpu", ["gpu:0", "gpu:1"], 2),
    ],
)
def test_parse_device_string_grammar(text, kind, devices, count):
    """The cuda and gpu prefixes share one grammar: X, XxN, X:N and X:0,1 (or X:0,X:1)."""
    spec = parse_device_string(text)
    assert (spec.kind, spec.devices, spec.count) == (kind, devices, count)


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("gpux0", "must be >= 1"),
        ("cudax0", "must be >= 1"),
        ("cudax-1", "must be >= 1"),
        ("0,1", "shorthand '0' without prefix"),
        ("tpu:0", "Invalid device"),
        ("cuda:", "missing index"),
        ("cuda:-1", "non-negative"),
        ("gpu:", "missing index"),
        ("gpu:0,-1", "non-negative"),
        ("gpu:abc", "index must be integer"),
        ("cuda:abc", "index must be integer"),
        ("cuda:0,gpu:1", "one GPU kind"),
        ("cuda:1,1", "names cuda:1 twice"),
        ("gpu:0,gpu:0", "names gpu:0 twice"),
        ("gpus", "Invalid device"),
        ("mps", "Invalid device"),
    ],
)
def test_parse_device_string_rejects(text, match):
    """Malformed strings, mixed kinds and a GPU named twice are rejected, as CUDA refuses a repeated GPU."""
    with pytest.raises(ValueError, match=match):
        parse_device_string(text)


@pytest.mark.parametrize(
    ("gpus", "requested", "resolved"),
    [
        (2, "gpu", "cuda"),
        (2, "gpux2", "cudax2"),
        (2, "gpu:1", "cuda:1"),
        (2, "gpu:0,1", "cuda:0,cuda:1"),
        (0, "cpu", "cpu"),
        (0, "cuda:3", "cuda:3"),
        (0, "modal", "modal"),
    ],
)
def test_resolve_device(monkeypatch, gpus, requested, resolved):
    """A gpu request becomes cuda with the same count or virtual indices; other devices pass through."""
    install_fake_gpus(monkeypatch, gpus)
    assert resolve_device(requested) == resolved
    assert resolve_device(resolved) == resolved


@pytest.mark.parametrize(
    ("gpus", "requested", "error", "match"),
    [
        (2, "gpu:2", ValueError, "names GPU 2, but only 2 are visible"),
        (0, "gpu", RuntimeError, "needs a GPU, but none is visible"),
        (0, "gpux2", RuntimeError, "needs a GPU, but none is visible"),
        (0, "gpu:0", RuntimeError, "device='cpu'"),
        (1, "gpux2", ValueError, "asks for 2 GPUs, but only 1 are visible"),
    ],
)
def test_resolve_device_rejects(monkeypatch, gpus, requested, error, match):
    """An index past the visible GPUs, or any gpu form on a machine with none, raises; gpu never becomes cpu."""
    install_fake_gpus(monkeypatch, gpus)
    with pytest.raises(error, match=match):
        resolve_device(requested)


def _expected_physical(*logical_indices: int) -> str:
    """Map logical CUDA indices to the expected physical device string.

    When CUDA_VISIBLE_DEVICES is set (e.g. "5,6,7"), logical index 0 maps to
    physical "5", logical 1 to "6", etc. Without it, logical == physical.
    """
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd and cvd.strip():
        devices = [d.strip() for d in cvd.split(",")]
        return ",".join(devices[i] for i in logical_indices)
    return ",".join(str(i) for i in logical_indices)


# ── determine_visible_devices() ──────────────────────────────────────────────


def test_determine_visible_devices_cpu():
    """Test CUDA_VISIBLE_DEVICES for CPU."""
    assert determine_visible_devices("cpu") == ""


def test_determine_visible_devices_single_auto():
    """Test CUDA_VISIBLE_DEVICES for single auto-allocate."""
    assert determine_visible_devices("cuda") == _expected_physical(0)


def test_determine_visible_devices_invalid_index_exceeds_gpus():
    """Test that device index exceeding available GPUs raises ValueError."""
    # This test assumes system has fewer than 100 GPUs.
    # Error message depends on whether any GPUs exist at all and on parent CUDA_VISIBLE_DEVICES.
    with pytest.raises(ValueError, match=r"out of range|exceeds|no GPUs detected|>= visible GPU count"):
        determine_visible_devices("cuda:100")

    with pytest.raises(ValueError, match=r"out of range|exceeds|no GPUs detected|>= visible GPU count"):
        determine_visible_devices("cuda:50,51")


# ── Device count requirement parsing ─────────────────────────────────────────


def test_parse_device_count_exact():
    """Test parsing exact device count specifications."""
    from proto_tools.utils.device import parse_device_count_requirement

    # Single device
    result = parse_device_count_requirement("1")
    assert result == {"min": 1, "max": 1}

    # Two devices
    result = parse_device_count_requirement("2")
    assert result == {"min": 2, "max": 2}


def test_parse_device_count_range():
    """Test parsing range device count specifications."""
    from proto_tools.utils.device import parse_device_count_requirement

    # 1-2 devices
    result = parse_device_count_requirement("1-2")
    assert result == {"min": 1, "max": 2}

    # 1-4 devices
    result = parse_device_count_requirement("1-4")
    assert result == {"min": 1, "max": 4}


def test_parse_device_count_open_ended():
    """Test parsing open-ended device count specifications."""
    from proto_tools.utils.device import parse_device_count_requirement

    # At least 1 device
    result = parse_device_count_requirement(">=1")
    assert result == {"min": 1, "max": None}

    # At most 2 devices
    result = parse_device_count_requirement("<=2")
    assert result == {"min": None, "max": 2}


def test_parse_device_count_combined():
    """Test parsing combined device count specifications."""
    from proto_tools.utils.device import parse_device_count_requirement

    # 1 to 4 devices
    result = parse_device_count_requirement(">=1,<=4")
    assert result == {"min": 1, "max": 4}

    # Order shouldn't matter
    result = parse_device_count_requirement("<=4,>=1")
    assert result == {"min": 1, "max": 4}


def test_parse_device_count_invalid():
    """Test that invalid device count specifications raise ValueError."""
    from proto_tools.utils.device import parse_device_count_requirement

    # Invalid format
    with pytest.raises(ValueError, match="Invalid device count"):
        parse_device_count_requirement("abc")

    # Negative count (will be parsed as invalid range)
    with pytest.raises(ValueError, match="Invalid device count"):
        parse_device_count_requirement("-1")

    # Invalid range (min > max)
    with pytest.raises(ValueError, match="cannot exceed maximum"):
        parse_device_count_requirement("3-1")

    # Zero count
    with pytest.raises(ValueError, match="must be >= 1"):
        parse_device_count_requirement("0")


def test_validate_device_allocation_within_range():
    """Test validation passes when allocation is within range."""
    from proto_tools.utils.device import validate_device_allocation

    # Exact match
    validate_device_allocation(1, "1", "test-tool")

    # Within range
    validate_device_allocation(1, "1-2", "test-tool")
    validate_device_allocation(2, "1-2", "test-tool")

    # Open-ended lower bound
    validate_device_allocation(5, ">=1", "test-tool")


def test_validate_device_allocation_over_allocation(caplog):
    """Test validation warns on over-allocation (more than max)."""
    import logging

    from proto_tools.utils.device import validate_device_allocation

    with caplog.at_level(logging.WARNING):
        # Requesting 2 devices for tool that needs exactly 1
        validate_device_allocation(2, "1", "test-tool")
        assert "requires at most 1 device(s), but 2 requested" in caplog.text

        caplog.clear()

        # Requesting 3 devices for tool that needs at most 2
        validate_device_allocation(3, "<=2", "test-tool")
        assert "requires at most 2 device(s), but 3 requested" in caplog.text


def test_validate_device_allocation_under_allocation():
    """Test validation raises error on under-allocation (fewer than min)."""
    from proto_tools.utils.device import validate_device_allocation

    # Requesting 1 device for tool that needs 2
    with pytest.raises(ValueError, match="requires at least 2"):
        validate_device_allocation(1, "2", "test-tool")

    # Requesting 1 device for tool that needs at least 2
    with pytest.raises(ValueError, match="requires at least 2"):
        validate_device_allocation(1, ">=2", "test-tool")

    # Requesting 0 devices for tool that needs 1-2
    with pytest.raises(ValueError, match="requires at least 1"):
        validate_device_allocation(0, "1-2", "test-tool")


# ── CUDA_VISIBLE_DEVICES mapping ─────────────────────────────────────────────


def test_determine_visible_devices_with_parent_cuda_visible_devices(monkeypatch):
    """Test that determine_visible_devices correctly maps logical to physical devices."""
    # Simulate parent process with CUDA_VISIBLE_DEVICES=3,5,7
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    # Logical cuda:0 should map to physical GPU 3
    assert determine_visible_devices("cuda:0") == "3"

    # Logical cuda:1 should map to physical GPU 5
    assert determine_visible_devices("cuda:1") == "5"

    # Logical cuda:2 should map to physical GPU 7
    assert determine_visible_devices("cuda:2") == "7"

    # Multi-device: logical cuda:0,1 should map to physical 3,5
    assert determine_visible_devices("cuda:0,1") == "3,5"

    # Multi-device: logical cuda:1,2 should map to physical 5,7
    assert determine_visible_devices("cuda:1,2") == "5,7"


def test_determine_visible_devices_with_single_parent_device(monkeypatch):
    """Test mapping when parent has only one visible device."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4")

    # Only cuda:0 should be valid
    assert determine_visible_devices("cuda:0") == "4"


def test_determine_visible_devices_auto_allocate_with_parent(monkeypatch):
    """Test auto-allocation respects parent CUDA_VISIBLE_DEVICES."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4")

    # Auto-allocate single GPU should use first visible device
    assert determine_visible_devices("cuda") == "2"


def test_determine_visible_devices_parent_with_spaces(monkeypatch):
    """Test that parent CUDA_VISIBLE_DEVICES with spaces is handled correctly."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", " 3, 5 , 7 ")

    assert determine_visible_devices("cuda:0") == "3"
    assert determine_visible_devices("cuda:1") == "5"
    assert determine_visible_devices("cuda:2") == "7"


def test_determine_visible_devices_empty_parent(monkeypatch):
    """Test behavior when CUDA_VISIBLE_DEVICES is set but empty."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    # Empty CUDA_VISIBLE_DEVICES means no GPUs are visible, so cuda:0 should fail
    with pytest.raises(ValueError, match="no GPUs detected"):
        determine_visible_devices("cuda:0")


def test_determine_visible_devices_cpu_ignores_parent(monkeypatch):
    """Test that CPU device ignores parent CUDA_VISIBLE_DEVICES."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    assert determine_visible_devices("cpu") == ""


# ── determine_visible_devices(): List Input ───────────────────────────────────


def test_determine_visible_devices_list_skips_non_cuda(monkeypatch):
    """Non-CUDA entries (cpu) are skipped in list input."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    assert determine_visible_devices(["cuda:0", "cpu"]) == "3"


def test_determine_visible_devices_list_cpu_only():
    """List with only cpu entries returns empty string."""
    result = determine_visible_devices(["cpu"])
    assert result == ""


def test_determine_visible_devices_list_with_parent(monkeypatch):
    """List input respects CUDA_VISIBLE_DEVICES mapping."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    result = determine_visible_devices(["cuda:0", "cuda:2"])
    assert result == "3,7"


def test_determine_visible_devices_list_deduplicates(monkeypatch):
    """Duplicate CUDA indices are deduplicated in output."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    result = determine_visible_devices(["cuda:0", "cuda:0", "cuda:1"])
    assert result == "3,5"


def test_determine_visible_devices_list_invalid_index():
    """List with an out-of-range CUDA index raises ValueError."""
    with pytest.raises(ValueError, match=r"out of range|exceeds|no GPUs|>= visible GPU count"):
        determine_visible_devices(["cuda:0", "cuda:100"])


def test_determine_visible_devices_list_no_gpus(monkeypatch):
    """List with CUDA devices on a no-GPU system raises ValueError."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    with pytest.raises(ValueError, match="no GPUs detected"):
        determine_visible_devices(["cuda:0"])


def test_determine_visible_devices_list_int_entries(monkeypatch):
    """List of int entries maps through CUDA_VISIBLE_DEVICES like cuda:N strings."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,5,7")

    assert determine_visible_devices([0, 1]) == "3,5"


def test_determine_visible_devices_list_int_invalid():
    """List with out-of-range int raises ValueError."""
    with pytest.raises(ValueError, match=r"out of range|exceeds|no GPUs|>= visible GPU count"):
        determine_visible_devices([100])


# ── CUDA_VISIBLE_DEVICES as the CUDA runtime reads it ────────────────────────
# Expected values are what libcuda's cuDeviceGetCount reported: _ONE_GPU on an H100 host (driver
# 560), _EIGHT_GPUS on an 8x H100 host (driver 535), each value in a fresh process.

_UUID = "GPU-1234abcd-0000-1111-2222-333344445555"
_ONE_GPU = [(0, _UUID)]
_EIGHT_GPUS = [(i, f"GPU-{i}{i}{i}{i}aaaa-0000-0000-0000-00000000000{i}") for i in range(8)]


@pytest.mark.parametrize(
    ("raw", "gpus", "honoured"),
    [
        (None, _ONE_GPU, None),
        ("", _ONE_GPU, []),
        ("2,,3", _ONE_GPU, []),
        ("3,7", _ONE_GPU, []),
        ("1,0", _ONE_GPU, []),
        (",0", _ONE_GPU, []),
        ("x,0", _ONE_GPU, []),
        ("GPU-bogus,0", _ONE_GPU, []),
        (" 1 , 0 ", _ONE_GPU, []),
        ("0,-1,1", _ONE_GPU, ["0"]),
        ("0,,0", _ONE_GPU, ["0"]),
        ("0,x", _ONE_GPU, ["0"]),
        ("0,7", _ONE_GPU, ["0"]),
        (" 0 , 1", _ONE_GPU, ["0"]),
        (_UUID, _ONE_GPU, [_UUID]),
        (_UUID[:12], _ONE_GPU, [_UUID]),
        (f"bogus,{_UUID}", _ONE_GPU, []),
        ("\u00b2", _ONE_GPU, []),  # a non-ASCII digit is malformed
        ("0,\u00b2", _ONE_GPU, ["0"]),
        ("3,1", _EIGHT_GPUS, ["3", "1"]),
        ("2,1,0", _EIGHT_GPUS, ["2", "1", "0"]),
        ("7,0", _EIGHT_GPUS, ["7", "0"]),
        ("8,0", _EIGHT_GPUS, []),
        ("1,x,2", _EIGHT_GPUS, ["1"]),
        (" 3 , 1 ", _EIGHT_GPUS, ["3", "1"]),
        ("1,1", _EIGHT_GPUS, []),
        ("1,1,2", _EIGHT_GPUS, []),
        ("0,0,1", _EIGHT_GPUS, []),
        # Measured against CUDA: the first entry's form (index or UUID) holds; an entry of the other form ends the list
        (f"0,{_UUID}", _ONE_GPU, ["0"]),
        (f"2,{_EIGHT_GPUS[3][1]}", _EIGHT_GPUS, ["2"]),
        (f"2,{_EIGHT_GPUS[3][1]},4", _EIGHT_GPUS, ["2"]),
        (f"{_EIGHT_GPUS[2][1]},3", _EIGHT_GPUS, [_EIGHT_GPUS[2][1]]),
        (f"{_EIGHT_GPUS[2][1]},{_EIGHT_GPUS[3][1]},4", _EIGHT_GPUS, [_EIGHT_GPUS[2][1], _EIGHT_GPUS[3][1]]),
        (f"2,3,{_EIGHT_GPUS[4][1]}", _EIGHT_GPUS, ["2", "3"]),
        (f"{_EIGHT_GPUS[2][1]},{_EIGHT_GPUS[2][1]}", _EIGHT_GPUS, []),
        (",".join(uuid for _, uuid in reversed(_EIGHT_GPUS)), _EIGHT_GPUS, [u for _, u in reversed(_EIGHT_GPUS)]),
    ],
)
def test_cuda_visible_devices_parse_as_cuda_does(raw, gpus, honoured):
    assert device.parse_cuda_visible_devices(raw, gpus) == honoured


_FORMS = [
    None,
    "",
    "0,\u00b2",
    " ",
    "0",
    "3,1",
    " 3 , 1 ",
    "1,x,2",
    ",0",
    "0,,1",
    "1,1",
    "0,-1",
    _UUID,
    f"{_UUID},0",
    f"0,{_UUID}",
    f"{_UUID},{_UUID}",
    "MIG-a,MIG-b",
]


@pytest.mark.parametrize("raw", _FORMS)
def test_worker_helper_parses_cuda_visible_devices_like_the_host(raw):
    """Tool workers cannot import proto_tools, so they hold a copy of the parser; it must agree."""
    from proto_tools.utils.standalone_helpers_source.standalone_helpers.device import (
        parse_cuda_visible_devices as worker_parse,
    )

    assert worker_parse(raw) == device.parse_cuda_visible_devices(raw)


@pytest.mark.parametrize(
    ("raw", "physical"),
    [
        (None, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("0,2,5", [0, 2, 5]),
        ("3", [3]),
        ("3,1", [3, 1]),
        ("", []),
        ("0,99,100", [0]),
        (f"{_HOST_GPUS[5][1]},2", [5]),  # a UUID list stops at an index, as measured
        ("1,x,2", [1]),
        ("1,1", []),
    ],
)
def test_cuda_numbering_maps_to_nvidia_smi_indices(monkeypatch, caplog, raw, physical):
    """cuda:N is the Nth GPU CUDA honours; a truncated list is logged once, however often it is read."""
    import logging

    if raw is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", raw)
    with caplog.at_level(logging.WARNING):
        assert device.cuda_physical_indices() == physical
        assert number_of_visible_gpus() == len(physical)
    listed = [entry for entry in (raw or "").split(",") if entry.strip()]
    assert caplog.text.count("CUDA stops at") == (len(physical) < len(listed))


@pytest.mark.parametrize(
    ("gpus", "raw", "device_str", "pinned"),
    [(2, "", "cudax2", ""), (1, "GPU-fa", "cuda:0", "GPU-fake0")],
)
def test_pinning_writes_the_honoured_entries(monkeypatch, gpus, raw, device_str, pinned):
    """A pinned worker's CUDA_VISIBLE_DEVICES is the parent's honoured entry, UUIDs expanded."""
    install_fake_gpus(monkeypatch, gpus, cuda_visible_devices=raw)
    assert determine_visible_devices(device_str) == pinned


def test_workers_number_gpus_in_pci_order():
    from proto_tools.utils.persistent_worker import _build_subprocess_env

    assert _build_subprocess_env("cpu")["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_virtual_gpu_index_maps_to_physical_only_when_pinned(monkeypatch):
    """gpu:1 under CUDA_VISIBLE_DEVICES=6,4 is virtual cuda:1; only a pinned worker sees physical 4."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,4")
    resolved = resolve_device("gpu:1")
    assert resolved == "cuda:1"
    assert determine_visible_devices(resolved) == "4"
    with pytest.raises(ValueError, match="names GPU 2, but only 2 are visible"):
        resolve_device("gpu:2")


def test_gpu_memory_used_reads_the_physical_gpu_of_a_uuid_entry(monkeypatch):
    """A UUID entry in CUDA_VISIBLE_DEVICES maps cuda:0 to that GPU's nvidia-smi index."""
    from proto_tools.utils.device_manager import DeviceManager

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", _HOST_GPUS[5][1])
    monkeypatch.setattr(device, "get_gpu_memory_used_physical", lambda index: index * 2**20)
    DeviceManager.reset_instance()
    try:
        assert DeviceManager.get_instance().get_gpu_memory_used("cuda:0") == 5 * 2**20
    finally:
        DeviceManager.reset_instance()


def test_gpu_request_retries_a_cold_start_under_a_set_cuda_visible_devices(monkeypatch):
    """A CUDA_VISIBLE_DEVICES that names a GPU waits out nvidia-smi's cold start, and logs no truncation."""
    polls = {"n": 0}

    def gpus() -> int:
        polls["n"] += 1
        return 0 if polls["n"] <= 2 else 8

    monkeypatch.setattr(device.time, "sleep", lambda _s: None)
    install_fake_gpus(monkeypatch, gpus, cuda_visible_devices="0")
    assert resolve_device("gpu") == "cuda"
    assert "0" not in device._WARNED_CUDA_VISIBLE


@pytest.mark.parametrize("cvd", ["", "x,0", "1,1"])
def test_gpu_request_does_not_retry_a_cuda_visible_devices_that_hides_every_gpu(monkeypatch, cvd):
    """A value whose form hides every GPU cannot recover, so it is not polled."""
    monkeypatch.setattr(device.time, "sleep", lambda _s: pytest.fail("polled a value that can never show a GPU"))
    install_fake_gpus(monkeypatch, 8, cuda_visible_devices=cvd)
    with pytest.raises(RuntimeError, match="needs a GPU"):
        resolve_device("gpu")


@pytest.mark.parametrize("cvd", ["0", "0,1", None])
def test_cuda_visible_devices_cannot_create_gpus(monkeypatch, caplog, cvd):
    install_fake_gpus(monkeypatch, None, nvidia_smi=False, cuda_visible_devices=cvd)
    with caplog.at_level(logging.WARNING):
        assert number_of_visible_gpus() == 0
    assert "CUDA stops at" not in caplog.text, "no GPU list means nothing was truncated"
    with pytest.raises(RuntimeError, match="needs a GPU, but none is visible"):
        resolve_device("gpu")


def test_libcuda_inventory_stands_in_for_nvidia_smi(monkeypatch):
    monkeypatch.setattr(device, "_cuda_inventory", _REAL_CUDA_INVENTORY)
    monkeypatch.setattr(device, "_run_nvidia_smi_query", lambda *args: None)
    monkeypatch.setattr(device, "_libcuda_inventory", lambda: [(0, "GPU-aaaa"), (1, "GPU-bbbb")])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert device.cuda_physical_indices() == [1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bb")
    assert device.cuda_physical_indices() == [1]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert number_of_visible_gpus() == 2


def _driver_answers(monkeypatch, *answers: tuple[int, str]) -> list[int]:
    """Make the libcuda subprocess return ``answers`` in turn, with an empty cache; returns the call log."""
    calls: list[int] = []
    pending = iter(answers)

    def run(args, **kwargs):
        returncode, stdout = next(pending)
        calls.append(returncode)
        return subprocess.CompletedProcess(args, returncode, stdout, "")

    monkeypatch.setattr(device.ctypes, "CDLL", lambda name: None)
    monkeypatch.setattr(device.subprocess, "run", run)
    monkeypatch.setattr(device, "_LIBCUDA_INVENTORY", {})
    return calls


def test_libcuda_inventory_asks_the_driver_once_per_process(monkeypatch):
    """A failed answer is kept too, so a host without a usable driver starts one subprocess."""
    calls = _driver_answers(monkeypatch, (1, ""))
    assert [device._libcuda_inventory() for _ in range(3)] == [None, None, None]
    assert len(calls) == 1


@pytest.mark.parametrize("entry", ["resolve", "device_manager"])
def test_cold_start_retry_asks_the_driver_again(monkeypatch, entry):
    """The retry forgets the driver's failed answer, so a GPU that appears is found."""
    from proto_tools.utils.device_manager import DeviceManager

    calls = _driver_answers(monkeypatch, (1, ""), (0, "0, GPU-aaaa\n"))
    monkeypatch.setattr(device, "_cuda_inventory", _REAL_CUDA_INVENTORY)
    monkeypatch.setattr(device, "_run_nvidia_smi_query", lambda *args: None)
    monkeypatch.setattr(device.time, "sleep", lambda seconds: None)
    if entry == "resolve":
        assert device.resolve_device("gpu") == "cuda"
    else:
        monkeypatch.setattr("proto_tools.utils.device_manager.time.sleep", lambda seconds: None)
        assert DeviceManager()._resolve_gpu_devices("probe") == ["cuda:0"]
    assert len(calls) == 2


@pytest.mark.parametrize("cvd", [None, "1", ""])
def test_physical_count_ignores_cuda_visible_devices(monkeypatch, cvd):
    install_fake_gpus(monkeypatch, 3, cuda_visible_devices=cvd)
    assert device.number_of_physical_gpus() == 3
