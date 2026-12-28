"""tests/tool_infra_tests/test_device.py.

Tests for device string parsing, gpu resolution, and CUDA_VISIBLE_DEVICES generation.
"""

import logging
import subprocess

import pytest

from proto_tools.utils import device
from proto_tools.utils.device import (
    parse_device_string,
    resolve_device,
    visible_gpus,
)
from tests._gpu_mocks import fake_gpus, fake_inventory, install_fake_gpus

# Every test runs on the same fake 8-GPU machine, so CUDA_VISIBLE_DEVICES checks are hermetic
pytestmark = fake_gpus(8)

_HOST_GPUS = fake_inventory(8)
_REAL_CUDA_INVENTORY = device._cuda_inventory
_REAL_MPS_INVENTORY = device._mps_inventory
_REAL_RUN_TEXT = device._run_text


@pytest.mark.parametrize(
    ("text", "kind", "devices", "count"),
    [
        ("cpu", "cpu", ["cpu"], 1),
        ("modal", "modal", ["modal"], 1),
        *[
            row
            for x in ("cuda", "mps", "gpu")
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
    """The cuda, mps and gpu prefixes share one grammar: X, XxN, X:N and X:0,1 (or X:0,X:1)."""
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
    assert resolve_device(requested, kinds=("cuda",)) == resolved
    assert resolve_device(resolved, kinds=("cuda",)) == resolved


@pytest.mark.parametrize(
    ("gpus", "requested", "error", "match"),
    [
        (2, "gpu:2", ValueError, "names GPU 2, but only 2 are visible"),
        (0, "gpu", ValueError, "needs a GPU, but none is visible"),
        (0, "gpux2", ValueError, "needs a GPU, but none is visible"),
        (0, "gpu:0", ValueError, "device='cpu'"),
        (1, "gpux2", ValueError, "asks for 2 GPUs, but only 1 are visible"),
    ],
)
def test_resolve_device_rejects(monkeypatch, gpus, requested, error, match):
    """An index past the visible GPUs, or any gpu form on a machine with none, raises; gpu never becomes cpu."""
    install_fake_gpus(monkeypatch, gpus)
    with pytest.raises(error, match=match):
        resolve_device(requested, kinds=("cuda",))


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


def _pinned(*indices: int) -> str:
    """Return the CUDA_VISIBLE_DEVICES the cuda probe pins a worker on visible ``indices`` to."""
    return device.accelerator_probe("cuda").pin_env(list(indices))["CUDA_VISIBLE_DEVICES"]


@pytest.mark.parametrize(
    ("cvd", "indices", "physical"),
    [
        (None, (0,), "0"),
        ("3,5,7", (0,), "3"),
        ("3,5,7", (1, 2), "5,7"),
        (" 3, 5 , 7 ", (2,), "7"),
        ("3,5,7", (0, 0, 1), "3,5"),
    ],
)
def test_cuda_pin_maps_visible_indices_to_physical(monkeypatch, cvd, indices, physical):
    """A pinned worker's CUDA_VISIBLE_DEVICES lists the parent's entries for its visible indices, once each."""
    if cvd is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
    assert _pinned(*indices) == physical


@pytest.mark.parametrize(("cvd", "index", "match"), [("", 0, "no GPUs detected"), (None, 100, "out of range")])
def test_cuda_pin_rejects_an_index_not_visible(monkeypatch, cvd, index, match):
    if cvd is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", cvd)
    with pytest.raises(ValueError, match=match):
        _pinned(index)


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
        assert len(visible_gpus("cuda")) == len(physical)
    listed = [entry for entry in (raw or "").split(",") if entry.strip()]
    assert caplog.text.count("CUDA stops at") == (len(physical) < len(listed))


def test_pinning_writes_the_honoured_entries(monkeypatch):
    """A pinned worker's CUDA_VISIBLE_DEVICES is the parent's honoured entry, UUIDs expanded."""
    install_fake_gpus(monkeypatch, 1, cuda_visible_devices="GPU-fa")
    assert _pinned(0) == "GPU-fake0"


def test_workers_number_gpus_in_pci_order():
    from proto_tools.utils.persistent_worker import _build_subprocess_env

    assert _build_subprocess_env("cpu")["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_virtual_gpu_index_maps_to_physical_only_when_pinned(monkeypatch):
    """gpu:1 under CUDA_VISIBLE_DEVICES=6,4 is virtual cuda:1; only a pinned worker sees physical 4."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6,4")
    resolved = resolve_device("gpu:1", kinds=("cuda",))
    assert resolved == "cuda:1"
    assert _pinned(1) == "4"
    with pytest.raises(ValueError, match="names GPU 2, but only 2 are visible"):
        resolve_device("gpu:2", kinds=("cuda",))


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
    assert resolve_device("gpu", kinds=("cuda",)) == "cuda"
    assert "0" not in device._WARNED_CUDA_VISIBLE


@pytest.mark.parametrize("cvd", ["", "x,0", "1,1"])
def test_gpu_request_does_not_retry_a_cuda_visible_devices_that_hides_every_gpu(monkeypatch, cvd):
    """A value whose form hides every GPU cannot recover, so it is not polled."""
    monkeypatch.setattr(device.time, "sleep", lambda _s: pytest.fail("polled a value that can never show a GPU"))
    install_fake_gpus(monkeypatch, 8, cuda_visible_devices=cvd)
    with pytest.raises(ValueError, match="needs a GPU"):
        resolve_device("gpu", kinds=("cuda",))


@pytest.mark.parametrize("cvd", ["0", "0,1", None])
def test_cuda_visible_devices_cannot_create_gpus(monkeypatch, caplog, cvd):
    install_fake_gpus(monkeypatch, None, nvidia_smi=False, cuda_visible_devices=cvd)
    with caplog.at_level(logging.WARNING):
        assert len(visible_gpus("cuda")) == 0
    assert "CUDA stops at" not in caplog.text, "no GPU list means nothing was truncated"
    with pytest.raises(ValueError, match="needs a GPU, but none is visible"):
        resolve_device("gpu", kinds=("cuda",))


def test_libcuda_inventory_stands_in_for_nvidia_smi(monkeypatch):
    monkeypatch.setattr(device, "_cuda_inventory", _REAL_CUDA_INVENTORY)
    monkeypatch.setattr(device.platform, "system", lambda: "Linux")
    monkeypatch.setattr(device, "_run_nvidia_smi_query", lambda *args: None)
    monkeypatch.setattr(device, "_libcuda_inventory", lambda: [(0, "GPU-aaaa"), (1, "GPU-bbbb")])
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    assert device.cuda_physical_indices() == [1]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-bb")
    assert device.cuda_physical_indices() == [1]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert len(visible_gpus("cuda")) == 2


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
    monkeypatch.setattr(device.platform, "system", lambda: "Linux")
    monkeypatch.setattr(device, "_run_nvidia_smi_query", lambda *args: None)
    monkeypatch.setattr(device.time, "sleep", lambda seconds: None)
    if entry == "resolve":
        assert device.resolve_device("gpu", kinds=("cuda",)) == "cuda"
    else:
        monkeypatch.setattr("proto_tools.utils.device_manager.time.sleep", lambda seconds: None)
        assert DeviceManager()._resolve_gpu_devices("probe", "cuda") == ["cuda:0"]
    assert len(calls) == 2


@pytest.mark.parametrize("cvd", [None, "1", ""])
def test_physical_count_ignores_cuda_visible_devices(monkeypatch, cvd):
    install_fake_gpus(monkeypatch, 3, cuda_visible_devices=cvd)
    assert device.number_of_physical_gpus() == 3


# ── Accelerator probes ───────────────────────────────────────────────────────

_AGX_STATS = '"model" = "Apple M1 Max"\n"PerformanceStatistics" = {"In use system memory"=1500000000}'


def _fake_mac_queries(monkeypatch):
    """Answer the Apple GPU's ioreg and sysctl queries with fixed text."""
    answers = {"ioreg": _AGX_STATS, "sysctl": "68719476736\n"}
    monkeypatch.setattr(device, "_run_text", lambda *args: answers[args[0]])


@pytest.mark.parametrize(("ioreg", "visible"), [(_AGX_STATS, ["mps:0"]), ("", [])])
def test_apple_silicon_without_an_apple_gpu_reports_none(monkeypatch, ioreg, visible):
    """A macOS VM is Darwin/arm64 with no AGXAccelerator (ioreg prints nothing), so it has no mps device."""
    monkeypatch.setattr(device.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(device.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(device, "_mps_inventory", _REAL_MPS_INVENTORY)
    monkeypatch.setattr(device, "_run_text", lambda *args: {"ioreg": ioreg, "sysctl": "68719476736\n"}[args[0]])
    _REAL_MPS_INVENTORY.cache_clear()
    probe = device.accelerator_probe("mps")
    try:
        assert probe.visible() == visible
        assert probe.driver_present() is bool(visible)
        assert len(probe.memory_info()) == len(visible)
    finally:
        _REAL_MPS_INVENTORY.cache_clear()


def test_visible_gpus_lists_cuda_before_mps(monkeypatch):
    """Visible devices follow ACCELERATOR_KINDS order, and a kind filter keeps one kind."""
    install_fake_gpus(monkeypatch, 2, mps=1)
    assert [str(gpu) for gpu in visible_gpus()] == ["cuda:0", "cuda:1", "mps:0"]
    assert visible_gpus("mps") == [device.GPUDevice("mps", 0)]


@pytest.mark.parametrize(("hidden", "shown"), [("mps", ["cuda:0"]), ("CUDA", ["mps:0"]), ("cuda, mps", [])])
def test_hidden_accelerators_report_no_device(monkeypatch, hidden, shown):
    """PROTO_HIDDEN_ACCELERATORS hides each kind it names, case-insensitively, from functional queries."""
    install_fake_gpus(monkeypatch, 1, mps=1)
    monkeypatch.setenv(device.HIDDEN_ACCELERATORS_ENV_VAR, hidden)
    assert [str(gpu) for gpu in visible_gpus()] == shown


def test_hidden_mps_fails_resolution(monkeypatch):
    """A hidden kind cannot be resolved, and a generic gpu skips it."""
    install_fake_gpus(monkeypatch, 1, mps=1)
    monkeypatch.setenv(device.HIDDEN_ACCELERATORS_ENV_VAR, "mps")
    assert resolve_device("gpu", kinds=("mps", "cuda")) == "cuda"
    with pytest.raises(ValueError, match="PROTO_HIDDEN_ACCELERATORS"):
        resolve_device("gpu", kinds=("mps",))


def test_display_memory_ignores_hidden_accelerators(monkeypatch):
    """Display shows the whole machine, so a hidden Apple GPU still lists its memory."""
    install_fake_gpus(monkeypatch, 0, mps=1)
    _fake_mac_queries(monkeypatch)
    monkeypatch.setenv(device.HIDDEN_ACCELERATORS_ENV_VAR, "mps")
    (gpu,) = device.get_gpu_memory_info("mps")
    assert (gpu.kind, gpu.index, gpu.name) == ("mps", 0, "Apple M1 Max")
    assert (gpu.total_bytes, gpu.used_bytes) == (68719476736, 1500000000)


def test_mps_memory_used_is_functional(monkeypatch):
    """memory_used reads a visible Apple GPU, and reports 0 for a hidden one."""
    install_fake_gpus(monkeypatch, 0, mps=1)
    _fake_mac_queries(monkeypatch)
    probe = device.accelerator_probe("mps")
    assert probe.memory_used(0) == 1500000000
    monkeypatch.setenv(device.HIDDEN_ACCELERATORS_ENV_VAR, "mps")
    assert probe.memory_used(0) == 0


def test_probe_pin_and_hide_env(monkeypatch):
    """The cuda probe pins by physical index in PCI order; mps needs no pin and hides through PROTO_HIDDEN_ACCELERATORS."""
    install_fake_gpus(monkeypatch, 4, cuda_visible_devices="2,3")
    cuda, mps = device.accelerator_probe("cuda"), device.accelerator_probe("mps")
    assert cuda.hide_env() == {"CUDA_VISIBLE_DEVICES": ""}
    assert mps.pin_env([0]) == {}
    assert mps.hide_env() == {device.HIDDEN_ACCELERATORS_ENV_VAR: "mps"}
    monkeypatch.setenv(device.HIDDEN_ACCELERATORS_ENV_VAR, "cuda")
    assert mps.hide_env() == {device.HIDDEN_ACCELERATORS_ENV_VAR: "cuda,mps"}


def test_unknown_accelerator_probe_is_rejected():
    """Only the kinds in ACCELERATOR_KINDS have a probe."""
    with pytest.raises(ValueError):
        device.accelerator_probe("tpu")


def test_functional_paths_never_read_display_helpers(monkeypatch):
    """Resolution, visibility and memory use never call a display helper."""
    from proto_tools.utils.device_manager import DeviceManager

    install_fake_gpus(monkeypatch, 2, mps=1)
    _fake_mac_queries(monkeypatch)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a functional path read a display helper")

    for name in (
        "_cuda_memory_info",
        "_cuda_process_memory",
        "_mps_memory_info",
        "get_gpu_memory_info",
        "get_gpu_process_memory",
    ):
        monkeypatch.setattr(device, name, refuse)
    monkeypatch.setattr(device, "get_gpu_memory_used_physical", lambda _index: 7)

    assert len(visible_gpus()) == 3
    assert resolve_device("gpux2", kinds=device.ACCELERATOR_KINDS) == "cudax2"
    assert resolve_device("gpu", kinds=("mps",)) == "mps"
    assert device.accelerator_probe("cuda").memory_used(1) == 7
    assert device.accelerator_probe("mps").memory_used(0) == 1500000000
    assert DeviceManager.__new__(DeviceManager).get_gpu_memory_used("cuda:0") == 7


@pytest.mark.skipif(not _REAL_MPS_INVENTORY(), reason="needs an Apple GPU, which a macOS VM does not have")
def test_real_mps_probe_on_apple_silicon(monkeypatch):
    """On Apple silicon the real probe sees one Apple GPU and reads its memory."""
    monkeypatch.setattr(device, "_mps_inventory", _REAL_MPS_INVENTORY)
    monkeypatch.setattr(device, "_run_text", _REAL_RUN_TEXT)
    probe = device.accelerator_probe("mps")
    assert probe.visible() == ["mps:0"]
    (gpu,) = probe.memory_info()
    assert gpu.total_bytes > 0
    assert 0 < probe.memory_used(0) <= gpu.total_bytes


@pytest.mark.parametrize(
    ("device_id", "used"), [("mps:1", 6), (" mps:1 ", 6), ("cuda", 0), ("cuda:0,1", 0), ("cpu", 0)]
)
def test_gpu_memory_used_reads_the_one_device_the_string_names(monkeypatch, device_id, used):
    from types import SimpleNamespace

    from proto_tools.utils import device_manager
    from proto_tools.utils.device_manager import DeviceManager

    monkeypatch.setattr(device_manager, "accelerator_probe", lambda _kind: SimpleNamespace(memory_used=lambda i: i + 5))
    assert DeviceManager.__new__(DeviceManager).get_gpu_memory_used(device_id) == used


def _fake_nvidia_smi(monkeypatch, memory_used: str, process_rows: dict[str, str]) -> list[tuple[str, ...]]:
    """Answer memory.used with *memory_used* and a per-GPU compute-apps query with *process_rows*[--id]."""
    asked: list[tuple[str, ...]] = []

    def query(*args: str) -> str:
        asked.append(args)
        gpu = args[0].removeprefix("--id=")
        return memory_used if "--query-gpu=memory.used" in args else process_rows.get(gpu, "")

    monkeypatch.setattr(device, "_run_nvidia_smi_query", query)
    return asked


@pytest.mark.parametrize(
    ("memory_used", "process_rows", "expected_mib"),
    [
        ("12000\n", {"1": "4334\n236\n"}, 12000),  # a discrete GPU reports memory.used
        ("[N/A]\n", {"1": "4334\n236\n", "0": "9999\n"}, 4570),  # unified memory: that GPU's processes
        ("[N/A]\n", {"1": ""}, 0),  # unified memory with no compute process
        ("[N/A]\n", {"1": "[N/A]\n"}, 0),  # neither reading parses: unchanged, 0
    ],
)
def test_gpu_memory_used_physical_sums_processes_on_unified_memory(
    monkeypatch, memory_used, process_rows, expected_mib
):
    """A unified-memory GPU (GB10, DGX Spark) reports memory.used as ``[N/A]`` and nvidia-smi still exits 0.

    So the failure looks like a successful read of nothing; that GPU's compute processes give its use instead.
    """
    asked = _fake_nvidia_smi(monkeypatch, memory_used, process_rows)
    assert device.get_gpu_memory_used_physical(1) == expected_mib * 2**20
    if memory_used.strip().isdigit():
        assert asked == [asked[0]]  # a discrete GPU never asks for its processes


def test_cuda_memory_info_keeps_a_unified_gpu_and_drops_only_an_unreadable_one(monkeypatch):
    """GB10 reports ``[N/A]`` for memory.total, used and free; it keeps its entry with the machine's memory.

    Only that signature means unified memory. A discrete GPU whose fields are garbage for any other
    reason is left out rather than given the machine's RAM, and it takes no other GPU with it.
    """
    rows = "\n".join(
        [
            "0, NVIDIA H100 80GB HBM3, 81559, 1200, 80359",
            "1, NVIDIA GB10, [N/A], [N/A], [N/A]",
            "2, NVIDIA H100 80GB HBM3, 81559, ERR!, 80359",
        ]
    )
    monkeypatch.setattr(device, "_run_nvidia_smi_query", lambda *_args: rows)
    monkeypatch.setattr(device, "get_gpu_memory_used_physical", lambda index: (index + 4) * 2**30)
    monkeypatch.setattr(device, "_machine_memory_bytes", lambda: 128 * 2**30)

    gpus = device._cuda_memory_info()
    assert [(g.index, g.name, g.total_bytes, g.used_bytes) for g in gpus] == [
        (0, "NVIDIA H100 80GB HBM3", 81559 * 2**20, 1200 * 2**20),
        (1, "NVIDIA GB10", 128 * 2**30, 5 * 2**30),
    ]
    assert gpus[1].free_bytes == 123 * 2**30


def test_cuda_inventory_asks_nothing_on_macos(monkeypatch):
    """On macOS, which has no NVIDIA driver, the cuda probe reports no GPU without running nvidia-smi or libcuda."""

    def refuse(*_args, **_kwargs):
        raise AssertionError("queried for NVIDIA GPUs on macOS")

    monkeypatch.setattr(device.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(device, "_run_nvidia_smi_query", refuse)
    monkeypatch.setattr(device, "_libcuda_inventory", refuse)
    assert _REAL_CUDA_INVENTORY() is None
