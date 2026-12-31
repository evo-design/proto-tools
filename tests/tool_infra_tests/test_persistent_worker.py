"""tests/tool_infra_tests/test_persistent_worker.py.

Tests for PersistentWorker and _worker_bootstrap.
"""

import collections
import json
import logging
import os
import re
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from proto_tools.utils import download_progress
from proto_tools.utils.logging_config import _TAG_PREFIX
from proto_tools.utils.persistent_worker import (
    PersistentWorker,
    _build_subprocess_env,
    _handle_raw_stderr_line,
    _parse_env_vars_file,
    _reemit_tagged_line,
)
from tests._gpu_mocks import install_fake_gpus

_STANDALONE_HELPERS_SOURCE = (
    Path(__file__).parent.parent.parent / "proto_tools" / "utils" / "standalone_helpers_source" / "standalone_helpers"
)


# ── Fixtures ─────────────────────────────────────────────────────────────────
@pytest.fixture
def echo_script(tmp_path: Path) -> Path:
    """A trivial standalone script that echoes input back."""
    script = tmp_path / "echo_script.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys

        def dispatch(input_dict):
            return {"echo": input_dict}

        if __name__ == "__main__":
            input_path, output_path = sys.argv[1], sys.argv[2]
            with open(input_path) as f:
                data = json.load(f)
            result = dispatch(data)
            with open(output_path, "w") as f:
                json.dump(result, f)
        """)
    )
    return script


@pytest.fixture
def adder_script(tmp_path: Path) -> Path:
    """A standalone script that adds two numbers, simulating stateful work."""
    script = tmp_path / "adder_script.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys

        _call_count = 0

        def dispatch(input_dict):
            global _call_count
            _call_count += 1
            a = input_dict["a"]
            b = input_dict["b"]
            return {"sum": a + b, "call_count": _call_count}

        if __name__ == "__main__":
            input_path, output_path = sys.argv[1], sys.argv[2]
            with open(input_path) as f:
                data = json.load(f)
            result = dispatch(data)
            with open(output_path, "w") as f:
                json.dump(result, f)
        """)
    )
    return script


@pytest.fixture
def error_script(tmp_path: Path) -> Path:
    """A standalone script that raises an error."""
    script = tmp_path / "error_script.py"
    script.write_text(
        textwrap.dedent("""\
        def dispatch(input_dict):
            raise ValueError("intentional test error")
        """)
    )
    return script


@pytest.fixture
def legacy_script(tmp_path: Path) -> Path:
    """A standalone script without dispatch(), using the legacy __main__ pattern."""
    script = tmp_path / "legacy_script.py"
    script.write_text(
        textwrap.dedent("""\
        import json, sys

        def run_greet(input_dict):
            name = input_dict.get("name", "world")
            return {"greeting": f"hello {name}"}

        def run_farewell(input_dict):
            name = input_dict.get("name", "world")
            return {"farewell": f"goodbye {name}"}

        if __name__ == "__main__":
            input_path, output_path = sys.argv[1], sys.argv[2]
            with open(input_path) as f:
                data = json.load(f)
            op = data["operation"]
            if op == "greet":
                result = run_greet(data)
            elif op == "farewell":
                result = run_farewell(data)
            else:
                raise ValueError(f"Unknown operation: {op}")
            with open(output_path, "w") as f:
                json.dump(result, f)
        """)
    )
    return script


@pytest.fixture
def noise_then_hang_script(tmp_path: Path) -> Path:
    """Writes a noise line to RAW fd 1, then hangs far past the test timeout."""
    script = tmp_path / "noise_hang.py"
    script.write_text(
        textwrap.dedent("""\
        import os, time

        def dispatch(input_dict):
            os.write(1, b"native-noise\\n")  # C-level write, bypasses sys.stdout->stderr redirect
            time.sleep(15)                    # >> test timeout; bounded so a regression can't hang CI
            return {"never": True}
        """)
    )
    return script


@pytest.fixture
def noise_then_result_script(tmp_path: Path) -> Path:
    """Writes a noise line to RAW fd 1, then returns normally."""
    script = tmp_path / "noise_result.py"
    script.write_text(
        textwrap.dedent("""\
        import os

        def dispatch(input_dict):
            os.write(1, b"native-noise\\n")  # noise the header-scan must skip
            return {"echo": input_dict}
        """)
    )
    return script


@pytest.fixture
def unterminated_noise_script(tmp_path: Path) -> Path:
    """Writes a partial line to RAW fd 1 and returns, as Vina's energy table does at verbosity 2."""
    script = tmp_path / "unterminated_noise.py"
    script.write_text(
        textwrap.dedent("""\
        import os

        def dispatch(input_dict):
            os.write(1, b"Flex   - Receptor              : 0.00")  # no trailing newline
            return {"echo": input_dict}
        """)
    )
    return script


def _make_worker(script_path: Path, verbose: int = 0) -> PersistentWorker:
    """Create a PersistentWorker using the current Python (no venv needed)."""
    # Use the current Python's directory as a fake venv
    python_dir = Path(sys.executable).parent
    fake_venv = python_dir.parent  # e.g. /usr → /usr/bin/python
    return PersistentWorker(
        toolkit="test",
        env_path=fake_venv,
        script_path=script_path,
        device="cpu",
        verbose=verbose,
    )


# ── Basic send/receive ───────────────────────────────────────────────────────


def test_tool_env_path_injected(tmp_path: Path):
    """TOOL_VENV_PATH should be set in the subprocess environment."""
    script = tmp_path / "env_script.py"
    script.write_text(
        textwrap.dedent("""\
        import os

        def dispatch(input_dict):
            return {"env_path": os.environ.get("TOOL_VENV_PATH", "")}
        """)
    )
    worker = _make_worker(script)
    try:
        result = worker.send({})
        assert result["env_path"] == str(worker.env_path)
    finally:
        worker.stop()


def test_multiple_calls(adder_script: Path):
    worker = _make_worker(adder_script)
    try:
        r1 = worker.send({"a": 1, "b": 2})
        assert r1["sum"] == 3
        assert r1["call_count"] == 1

        r2 = worker.send({"a": 10, "b": 20})
        assert r2["sum"] == 30
        assert r2["call_count"] == 2  # Same process, counter incremented
    finally:
        worker.stop()


def test_error_handling(error_script: Path):
    worker = _make_worker(error_script)
    try:
        with pytest.raises(RuntimeError, match="intentional test error"):
            worker.send({"anything": True})
    finally:
        worker.stop()


# ── Read-path timeout (regression for silent hang) ───────────────────────────


def test_send_times_out_when_noise_precedes_hung_compute(noise_then_hang_script: Path):
    """A native-fd noise line before a hung forward pass must still trip the timeout, killing the worker."""
    worker = _make_worker(noise_then_hang_script)
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match="timed out waiting for response"):
            worker.send({"x": 1}, timeout=2)
        assert time.monotonic() - start < 8  # wall-clock guard: a regression must not hang
        assert not worker.alive, "a timed-out worker must be killed so a late reply cannot corrupt the next send"
    finally:
        worker.stop()


def test_noise_line_before_real_header_still_returns_result(noise_then_result_script: Path):
    """A native-fd noise line followed by a real PROTO header is skipped; the result returns."""
    worker = _make_worker(noise_then_result_script)
    try:
        assert worker.send({"v": 7}, timeout=10) == {"echo": {"v": 7}}
    finally:
        worker.stop()


@pytest.mark.parametrize("timeout", [10, None], ids=["deadline", "blocking"])
def test_unterminated_native_output_does_not_swallow_the_response(unterminated_noise_script: Path, timeout):
    """Native stdout without a trailing newline must not prefix the response header and hide it."""
    worker = _make_worker(unterminated_noise_script)
    results: list[dict] = []
    # A thread bounds the blocking read, which a regression would otherwise hang forever.
    caller = threading.Thread(
        target=lambda: results.extend(worker.send({"v": v}, timeout=timeout) for v in (7, 8)), daemon=True
    )
    try:
        caller.start()
        caller.join(15)
        assert results == [{"echo": {"v": 7}}, {"echo": {"v": 8}}]
    finally:
        worker.stop()


# ── Download-aware deadline ─────────────────────────────────────────────────


def _download_script(tmp_path: Path, grow_seconds: float, then_sleep: float) -> Path:
    """A standalone whose dispatch() grows a file in its HF cache, then sleeps, then returns."""
    script = tmp_path / "download_script.py"
    script.write_text(
        textwrap.dedent(f"""\
        import os, pathlib, time

        def dispatch(input_dict):
            blob = pathlib.Path(os.environ["HF_HOME"]) / "hub" / "blob.incomplete"
            blob.parent.mkdir(parents=True, exist_ok=True)
            end = time.monotonic() + {grow_seconds}
            with open(blob, "ab") as f:
                while time.monotonic() < end:
                    f.write(b"x" * 1024)
                    f.flush()
                    time.sleep(0.05)
            time.sleep({then_sleep})
            return {{"ok": True}}
        """)
    )
    return script


@pytest.fixture
def fast_download_polls(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point the model cache at ``tmp_path`` and check download progress every 0.2s."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("PROTO_DOWNLOAD_POLL_SECONDS", "0.2")
    # The scripts write KBs, not real downloads; count any growth so the tests stay small.
    monkeypatch.setattr(download_progress, "_MIN_GROWTH_BYTES", 1)


@pytest.mark.skip_ci  # sleeps out a real stall window; the clock, not the runner, sets its duration
@pytest.mark.usefixtures("fast_download_polls")
def test_send_does_not_charge_a_progressing_download(tmp_path: Path):
    """A request whose weights download keeps growing past ``timeout`` still returns."""
    worker = _make_worker(_download_script(tmp_path, grow_seconds=5, then_sleep=0))
    try:
        assert worker.send({}, timeout=2) == {"ok": True}
    finally:
        worker.stop()


@pytest.mark.skip_ci  # sleeps out a real stall window; the clock, not the runner, sets its duration
@pytest.mark.usefixtures("fast_download_polls")
def test_send_times_out_once_the_download_stalls(tmp_path: Path):
    """After the download stops growing the clock runs again, and the error reports the excluded time."""
    worker = _make_worker(_download_script(tmp_path, grow_seconds=3, then_sleep=20))
    start = time.monotonic()
    try:
        with pytest.raises(TimeoutError, match=r"after 2s \(excluding \d+s spent downloading weights\)"):
            worker.send({}, timeout=2)
        assert time.monotonic() - start < 12
        assert not worker.alive
    finally:
        worker.stop()


# ── _drain_stderr: tagged demux + raw handling ──────────────────────────────


@pytest.fixture
def stderr_emitter_script(tmp_path: Path) -> Path:
    """Standalone whose dispatch() writes a sentinel line to stderr."""
    script = tmp_path / "stderr_emitter.py"
    script.write_text(
        textwrap.dedent("""\
        import sys

        def dispatch(input_dict):
            sys.stderr.write(input_dict["msg"] + "\\n")
            sys.stderr.flush()
            return {"ok": True}
        """)
    )
    return script


def _wait_for_drain(worker: PersistentWorker, timeout: float = 2.0) -> None:
    """Stop the worker and join its drain thread for deterministic capture."""
    worker.stop()
    if worker._stderr_thread is not None:
        worker._stderr_thread.join(timeout=timeout)


def test_drain_handle_raw_line_collapses_progress_bar_to_last_frame():
    r"""``\r``-separated frames in one captured line keep only the last segment."""
    import collections as _c

    buf: _c.deque[str] = _c.deque(maxlen=20)
    line = "\rstep 25%\rstep 50%\rstep 75%\rstep 100%\n"
    _handle_raw_stderr_line(line, buf, raw_tee=False)
    assert list(buf) == ["step 100%"]


def test_drain_handle_raw_line_skips_blank_after_collapse():
    r"""A line that's just a bare ``\r`` should produce no ring buffer entry."""
    import collections as _c

    buf: _c.deque[str] = _c.deque(maxlen=20)
    _handle_raw_stderr_line("\r", buf, raw_tee=False)
    assert list(buf) == []


def test_drain_handle_raw_line_tees_to_parent_when_raw_tee_true(capfd):
    """Raw lines should be teed to ``sys.stderr`` when ``raw_tee`` is True."""
    import collections as _c

    buf: _c.deque[str] = _c.deque(maxlen=20)
    _handle_raw_stderr_line("plain stderr line\n", buf, raw_tee=True)
    captured = capfd.readouterr()
    assert "plain stderr line" in captured.err


def test_drain_handle_raw_line_quiet_when_raw_tee_false(capfd):
    """``raw_tee=False`` must keep the ring buffer populated but not write to stderr."""
    import collections as _c

    buf: _c.deque[str] = _c.deque(maxlen=20)
    sentinel = "QUIET_RAW_LINE_xyz"
    _handle_raw_stderr_line(f"{sentinel}\n", buf, raw_tee=False)
    captured = capfd.readouterr()
    assert sentinel not in captured.err
    assert sentinel in buf[-1]


def test_stderr_lines_buffer_is_bounded(monkeypatch: pytest.MonkeyPatch):
    """The per-worker stderr buffer must respect PROTO_WORKER_STDERR_BUFFER_LINES."""
    monkeypatch.setenv("PROTO_WORKER_STDERR_BUFFER_LINES", "5")
    # Construct via the proper init so the buffer reads the env var.
    worker = PersistentWorker(toolkit="test", env_path=Path("/fake"), script_path=Path("/fake/script.py"), device="cpu")
    for i in range(20):
        _handle_raw_stderr_line(f"line {i}\n", worker._stderr_lines, raw_tee=False)
    assert len(worker._stderr_lines) == 5
    # FIFO eviction: only the last 5 survived.
    assert list(worker._stderr_lines) == [f"line {i}" for i in range(15, 20)]


def test_stderr_lines_buffer_default_size(monkeypatch: pytest.MonkeyPatch):
    """Default buffer size is 20 lines when the env var is unset."""
    monkeypatch.delenv("PROTO_WORKER_STDERR_BUFFER_LINES", raising=False)
    worker = PersistentWorker(toolkit="test", env_path=Path("/fake"), script_path=Path("/fake/script.py"), device="cpu")
    assert worker._stderr_lines.maxlen == 20


def test_stderr_lines_buffer_invalid_env_falls_back_to_default(monkeypatch: pytest.MonkeyPatch):
    """Malformed env var should fall back to the default rather than crash."""
    monkeypatch.setenv("PROTO_WORKER_STDERR_BUFFER_LINES", "not_an_int")
    worker = PersistentWorker(toolkit="test", env_path=Path("/fake"), script_path=Path("/fake/script.py"), device="cpu")
    assert worker._stderr_lines.maxlen == 20


def test_drain_reemits_tagged_lines_under_worker_namespace(stderr_emitter_script: Path, monkeypatch):
    """A standalone emitting via the bridge handler should re-emit on proto_tools.worker.{toolkit}.*."""
    # Capture parent-side records on the worker namespace.
    captured: list[logging.LogRecord] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    parent = logging.getLogger("proto_tools.worker.test")
    handler = _Capture()
    parent.addHandler(handler)
    parent.setLevel(logging.DEBUG)

    # Standalone that emits a tagged log line via the bridge, importing the published helpers.
    standalone_dir = stderr_emitter_script.parent / "standalone"
    standalone_dir.mkdir(exist_ok=True)
    script_with_log = standalone_dir / "tagged_emitter.py"
    script_with_log.write_text(
        textwrap.dedent("""\
        from standalone_helpers import get_logger

        logger = get_logger("demo.module")

        def dispatch(input_dict):
            logger.info(input_dict["msg"], update_status=True)
            return {"ok": True}
        """)
    )
    # verbose=1 so the toolkit logger admits INFO records (level=0 sets WARNING).
    worker = _make_worker(script_with_log, verbose=1)
    sentinel = "TAGGED_REEMIT_xyz"
    try:
        worker.send({"msg": sentinel})
    finally:
        _wait_for_drain(worker)
        parent.removeHandler(handler)

    matches = [r for r in captured if sentinel in r.getMessage()]
    assert matches, f"sentinel not re-emitted; captured names: {[r.name for r in captured]}"
    record = matches[0]
    assert record.name.startswith("proto_tools.worker.test")
    assert getattr(record, "update_status", False) is True


# ── Legacy dispatch ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "op, name, expected",
    [
        ("greet", "Alice", {"greeting": "hello Alice"}),
        ("farewell", "Bob", {"farewell": "goodbye Bob"}),
    ],
)
def test_legacy_dispatch(legacy_script: Path, op, name, expected):
    worker = _make_worker(legacy_script)
    try:
        result = worker.send({"operation": op, "name": name})
        assert result == expected
    finally:
        worker.stop()


def test_legacy_unknown_operation(legacy_script: Path):
    worker = _make_worker(legacy_script)
    try:
        with pytest.raises(RuntimeError, match="Cannot dispatch operation"):
            worker.send({"operation": "nonexistent"})
    finally:
        worker.stop()


# ── Worker lifecycle ─────────────────────────────────────────────────────────


def test_send_cleans_up_when_response_unmatched_even_if_process_exited():
    """On a failed/garbled response the worker is always stopped, even if the process already exited."""
    worker = PersistentWorker(toolkit="t", env_path=Path("/x"), script_path=Path("/y"))
    proc = MagicMock()
    proc.poll.side_effect = [None] + [0] * 20  # alive at send() entry, then reports exited
    proc.stdin = MagicMock()
    proc.stdout = MagicMock()
    proc.stdout.readline.return_value = ""  # closed stdout → RuntimeError, no matching response
    worker._process = proc
    with patch.object(worker, "stop") as mock_stop, pytest.raises(RuntimeError):
        worker.send({"x": 1})
    mock_stop.assert_called_once()


def test_stop_never_raises_when_worker_survives_sigkill(caplog):
    """A worker that survives SIGTERM then SIGKILL must not crash stop().

    Such a worker is stuck in an uninterruptible GPU driver call; propagating the reap
    TimeoutExpired masks the caller's real error and aborts in-flight runs.
    """
    worker = PersistentWorker(toolkit="borzoi", env_path=Path("/x"), script_path=Path("/y"))
    proc = MagicMock()
    proc.pid = 4242
    proc.stdin.closed = False
    proc.stdout.closed = True
    proc.stderr.closed = True
    # Both the SIGTERM grace wait and the post-SIGKILL reap wait time out.
    proc.wait.side_effect = subprocess.TimeoutExpired(cmd="worker", timeout=10)
    worker._process = proc

    with patch.object(worker, "_killpg") as mock_killpg, caplog.at_level(logging.WARNING):
        worker.stop()  # must not raise

    # Escalated SIGTERM -> SIGKILL, then abandoned the unreapable process.
    sent_signals = [call.args[0] for call in mock_killpg.call_args_list]
    assert signal.SIGTERM in sent_signals
    assert signal.SIGKILL in sent_signals
    assert worker._process is None
    assert any("SIGKILL" in record.message for record in caplog.records)


def test_stop_warns_when_graceful_shutdown_times_out(caplog):
    """A worker that ignores SIGTERM but dies on SIGKILL should still surface a WARNING.

    The SIGTERM-grace timeout is the prod-visible signal for a slow/wedged teardown; in
    prod only proto_tools WARNING+ records surface, so a slow stop must not be DEBUG/INFO.
    """
    worker = PersistentWorker(toolkit="borzoi", env_path=Path("/x"), script_path=Path("/y"))
    proc = MagicMock()
    proc.pid = 4242
    proc.stdin.closed = False
    proc.stdout.closed = True
    proc.stderr.closed = True
    # SIGTERM grace wait times out; the post-SIGKILL reap then succeeds.
    proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="worker", timeout=10), 0]
    worker._process = proc

    with patch.object(worker, "_killpg"), caplog.at_level(logging.WARNING):
        worker.stop()

    assert worker._process is None
    assert any("SIGTERM" in record.message for record in caplog.records)
    # SIGKILL reaped it, so we must NOT also log the abandon warning.
    assert not any("abandoning" in record.message for record in caplog.records)


def test_request_heartbeat_warns_while_request_in_flight(monkeypatch, caplog):
    """A request that outlives the heartbeat interval emits a repeating WARNING.

    Makes a hung inference / model load visible live, before the send() timeout fires.
    """
    monkeypatch.setenv("PROTO_WORKER_HEARTBEAT_SECONDS", "0.05")
    worker = PersistentWorker(toolkit="borzoi", env_path=Path("/x"), script_path=Path("/y"))

    with caplog.at_level(logging.WARNING), worker._request_heartbeat("req123"):
        time.sleep(0.18)  # ~3 heartbeat intervals

    beats = [r for r in caplog.records if "still running" in r.message]
    assert len(beats) >= 1


def test_request_heartbeat_reports_a_download_without_a_timeout(tmp_path: Path, monkeypatch, caplog):
    """With no timeout there is no deadline measuring downloads, so the heartbeat watches the folders."""
    monkeypatch.setenv("PROTO_WORKER_HEARTBEAT_SECONDS", "0.1")
    worker = PersistentWorker(toolkit="bindcraft", env_path=Path("/x"), script_path=Path("/y"))
    worker._download_dirs = [tmp_path]
    stop = threading.Event()

    def download() -> None:
        with open(tmp_path / "blob.incomplete", "ab") as f:
            while not stop.wait(0.01):
                f.write(b"x" * download_progress._MIN_GROWTH_BYTES)

    writer = threading.Thread(target=download)
    with caplog.at_level(logging.WARNING), worker._request_heartbeat("req123", watch_downloads=True):
        writer.start()
        time.sleep(0.35)
        stop.set()
    writer.join()

    assert any("Downloading weights" in r.message for r in caplog.records)
    assert not any("may be wedged" in r.message for r in caplog.records)


def test_request_heartbeat_silent_for_fast_request(monkeypatch, caplog):
    """A request that completes within the interval emits no heartbeat noise."""
    monkeypatch.setenv("PROTO_WORKER_HEARTBEAT_SECONDS", "5")
    worker = PersistentWorker(toolkit="borzoi", env_path=Path("/x"), script_path=Path("/y"))

    with caplog.at_level(logging.WARNING), worker._request_heartbeat("req123"):
        pass  # returns immediately

    assert not any("still running" in r.message for r in caplog.records)


def test_request_heartbeat_disabled_when_interval_nonpositive(monkeypatch, caplog):
    """Setting the interval to 0 disables heartbeats entirely (escape hatch)."""
    monkeypatch.setenv("PROTO_WORKER_HEARTBEAT_SECONDS", "0")
    worker = PersistentWorker(toolkit="borzoi", env_path=Path("/x"), script_path=Path("/y"))

    with caplog.at_level(logging.WARNING), worker._request_heartbeat("req123"):
        time.sleep(0.05)

    assert not any("still running" in r.message for r in caplog.records)


def test_stop_and_restart(echo_script: Path):
    worker = _make_worker(echo_script)
    try:
        result = worker.send({"x": 1})
        assert result == {"echo": {"x": 1}}
        assert worker.alive

        worker.stop()
        assert not worker.alive

        # Should auto-restart on next send
        result = worker.send({"x": 2})
        assert result == {"echo": {"x": 2}}
        assert worker.alive
    finally:
        worker.stop()


def test_send_kills_worker_on_stale_frame(tmp_path: Path):
    """Mismatched-id raises AND kills the worker; the next dispatch must spawn fresh.

    Simulates the production scenario where an upstream-cancelled prior ``send()`` left
    a stale response in the pipe: a request is queued that the parent never reads the
    reply to, so that reply arrives ahead of the next call's.
    """
    script = tmp_path / "stale.py"
    script.write_text("def dispatch(input_dict):\n    return {'data': 'real'}\n")

    worker = _make_worker(script)
    try:
        worker.start()
        assert worker._process is not None and worker._process.stdin is not None
        worker._process.stdin.write(json.dumps({"id": "deadbeef", "input": {}}) + "\n")
        worker._process.stdin.flush()
        with pytest.raises(RuntimeError, match="mismatched id"):
            worker.send({"x": 1})
        assert not worker.alive

        clean = tmp_path / "clean.py"
        clean.write_text("def dispatch(input_dict):\n    return {'echo': input_dict}\n")
        worker.script_path = clean
        assert worker.send({"x": 2}) == {"echo": {"x": 2}}
    finally:
        worker.stop()


# ── Process group cleanup ───────────────────────────────────────────────────


def test_stop_kills_child_processes(tmp_path: Path):
    """stop() should kill subprocesses spawned by the worker script."""
    # Script that forks a long-lived child and reports its PID
    script = tmp_path / "forking_script.py"
    script.write_text(
        textwrap.dedent("""\
        import subprocess, sys

        def dispatch(input_dict):
            # Spawn a long-lived child process
            child = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(3600)"],
            )
            return {"child_pid": child.pid}
        """)
    )

    worker = _make_worker(script)
    try:
        result = worker.send({})
        child_pid = result["child_pid"]

        # Child should be alive
        os.kill(child_pid, 0)  # raises ProcessLookupError if dead

        worker.stop()

        # Both the worker and its child should be dead
        assert not worker.alive
        # Poll briefly; the child may take a moment to be reaped after
        # the process group receives SIGTERM.
        for _ in range(50):
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.1)
        with pytest.raises(ProcessLookupError, match="No such process"):
            os.kill(child_pid, 0)
    finally:
        worker.stop()


# ── Serialization ────────────────────────────────────────────────────────────


def test_serialize_tensor_like(tmp_path: Path):
    """_serialize() should handle objects with .detach(), .cpu(), .tolist()."""
    script = tmp_path / "tensor_script.py"
    script.write_text(
        textwrap.dedent("""\
        class FakeTensor:
            def __init__(self, data):
                self._data = data
            def detach(self):
                return self
            def cpu(self):
                return self
            def tolist(self):
                return self._data

        class FakeScalar:
            def __init__(self, val):
                self._val = val
            def detach(self):
                return self
            def cpu(self):
                return self
            def item(self):
                return self._val

        def dispatch(input_dict):
            return {
                "tensor": FakeTensor([1.0, 2.0, 3.0]),
                "scalar": FakeScalar(42),
                "nested": {"arr": FakeTensor([[1, 2], [3, 4]])},
                "plain": "hello",
            }
    """)
    )
    worker = _make_worker(script)
    try:
        result = worker.send({})
        assert result == {
            "tensor": [1.0, 2.0, 3.0],
            "scalar": 42,
            "nested": {"arr": [[1, 2], [3, 4]]},
            "plain": "hello",
        }
    finally:
        worker.stop()


# ── _parse_env_vars_file ─────────────────────────────────────────────────────


_EMPTY_RESULT = {"passthrough": [], "set": [], "no_passthrough": []}


def test_parse_env_vars_none_path():
    result = _parse_env_vars_file(None)
    assert result == _EMPTY_RESULT


def test_parse_env_vars_missing_file(tmp_path: Path):
    result = _parse_env_vars_file(tmp_path / "nonexistent.txt")
    assert result == _EMPTY_RESULT


def test_parse_env_vars_empty_file(tmp_path: Path):
    f = tmp_path / "env_vars.txt"
    f.write_text("")
    result = _parse_env_vars_file(f)
    assert result == _EMPTY_RESULT


@pytest.mark.parametrize(
    "section_text, expected",
    [
        ("[passthrough]\nHF_TOKEN\nHF_HOME\n", {"passthrough": ["HF_TOKEN", "HF_HOME"]}),
        ("[set]\nMY_VAR=${VENV_PATH}/data\n", {"set": ["MY_VAR=${VENV_PATH}/data"]}),
        ("[no_passthrough]\nLD_LIBRARY_PATH\nHF_TOKEN\n", {"no_passthrough": ["LD_LIBRARY_PATH", "HF_TOKEN"]}),
    ],
    ids=["passthrough", "set", "no_passthrough"],
)
def test_parse_env_vars_single_section(tmp_path: Path, section_text: str, expected: dict[str, list[str]]):
    """Each section parses correctly in isolation; other sections stay empty."""
    f = tmp_path / "env_vars.txt"
    f.write_text(section_text)
    result = _parse_env_vars_file(f)
    assert result == {**_EMPTY_RESULT, **expected}


def test_parse_env_vars_all_sections(tmp_path: Path):
    """All three sections in one file land in their own buckets."""
    f = tmp_path / "env_vars.txt"
    f.write_text("[passthrough]\nHF_TOKEN\n\n[set]\nFOO=${VENV_PATH}/bar\n\n[no_passthrough]\nLD_LIBRARY_PATH\n")
    result = _parse_env_vars_file(f)
    assert result == {
        "passthrough": ["HF_TOKEN"],
        "set": ["FOO=${VENV_PATH}/bar"],
        "no_passthrough": ["LD_LIBRARY_PATH"],
    }


def test_parse_env_vars_comments_and_blank_lines(tmp_path: Path):
    f = tmp_path / "env_vars.txt"
    f.write_text("# This is a comment\n\n[passthrough]\n# Another comment\nHF_TOKEN\n\nHF_HOME\n")
    result = _parse_env_vars_file(f)
    assert result["passthrough"] == ["HF_TOKEN", "HF_HOME"]


def test_parse_env_vars_unknown_section_warns(tmp_path: Path, caplog):
    f = tmp_path / "env_vars.txt"
    f.write_text("[bogus]\nFOO\n")
    with caplog.at_level(logging.WARNING):
        result = _parse_env_vars_file(f)
    assert "Unknown section" in caplog.text
    assert result == _EMPTY_RESULT


# ── _build_subprocess_env (whitelist-based) ──────────────────────────────────


def test_non_whitelisted_vars_are_absent(monkeypatch):
    """Conda activation vars, jupyter, mamba, and arbitrary vars must not leak."""
    leaked = {
        "CONDA_PREFIX": "/opt/conda",
        "CONDA_DEFAULT_ENV": "base",
        "CONDA_SHLVL": "4",
        "MAMBA_ROOT_PREFIX": "/opt/mamba",
        "JPY_PARENT_PID": "12345",
        "RDBASE": "/opt/rdkit",
        "SOME_RANDOM_VAR": "leaked",
    }
    for k, v in leaked.items():
        monkeypatch.setenv(k, v)

    # Without tool_env_path, none of these should appear
    env = _build_subprocess_env(device="cpu")
    for var in leaked:
        assert var not in env, f"{var} leaked into subprocess env"


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_foundation_bin_follows_host_path_on_worker_path(tmp_path: Path, device: str, monkeypatch):
    """Workers get the foundation env's bin/ after the host PATH and system dirs, so host tools still win."""
    host_bin = tmp_path / "host_bin"
    monkeypatch.setenv("PATH", f"{host_bin}:/usr/bin:/bin")
    venv = tmp_path / "tool_env"
    foundation_bin = tmp_path / ".foundation_env" / "bin"
    with patch("proto_tools.utils.foundation_env.active_foundation_bin", return_value=foundation_bin):
        path = _build_subprocess_env(device=device, tool_env_path=venv)["PATH"].split(":")
    assert path[0] == str(venv / "bin")
    foundation_index = path.index(str(foundation_bin))
    assert all(path.index(entry) < foundation_index for entry in (str(host_bin), "/usr/bin", "/bin"))


def test_worker_path_omits_foundation_bin_when_unused(tmp_path: Path, monkeypatch):
    """Hosts that satisfy the foundation contract keep their PATH unchanged."""
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    venv = tmp_path / "tool_env"
    with patch("proto_tools.utils.foundation_env.active_foundation_bin", return_value=None):
        path = _build_subprocess_env(device="cpu", tool_env_path=venv)["PATH"].split(":")
    assert not any(part.endswith(".foundation_env/bin") for part in path)


@pytest.mark.parametrize(
    "var",
    [
        "PROTO_LOCK_POLL_SECONDS",
        "PROTO_LOCK_STALL_SECONDS",
        "PROTO_LOCK_TIMEOUT_SECONDS",
        "PROTO_DOWNLOAD_STALL_SECONDS",
    ],
)
def test_download_lock_settings_reach_setup_scripts(monkeypatch, var):
    """The shared-download wait settings a user exports reach setup.sh and workers."""
    monkeypatch.setenv(var, "1234")
    assert _build_subprocess_env(device="cpu").get(var) == "1234"


def test_base_whitelist_vars_present(monkeypatch):
    """Whitelisted vars should be passed through when set."""
    monkeypatch.setenv("HOME", "/home/test")
    monkeypatch.setenv("LANG", "en_US.UTF-8")
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:8080")

    env = _build_subprocess_env(device="cpu")

    assert env["HOME"] == "/home/test"
    assert env["LANG"] == "en_US.UTF-8"
    assert env["HTTP_PROXY"] == "http://proxy:8080"


def test_missing_whitelist_vars_not_added(monkeypatch):
    """Whitelisted vars not in parent env should not appear."""
    monkeypatch.delenv("HTTP_PROXY", raising=False)
    monkeypatch.delenv("HTTPS_PROXY", raising=False)

    env = _build_subprocess_env(device="cpu")

    assert "HTTP_PROXY" not in env
    assert "HTTPS_PROXY" not in env


def test_tool_envs_override_reaches_the_worker(monkeypatch, tmp_path: Path):
    """A worker resolving a ToolInstance must land on its parent's envs root, not PROTO_HOME's."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PROTO_TOOL_ENVS", str(tmp_path / "worker-1"))

    env = _build_subprocess_env(device="cpu")

    assert env["PROTO_TOOL_ENVS"] == str(tmp_path / "worker-1")


@pytest.mark.parametrize("user_uv_cache", [None, "/custom/uv"])
def test_uv_cache_under_proto_home_and_no_pip_cache(monkeypatch, tmp_path: Path, user_uv_cache: str | None):
    """The uv cache sits under PROTO_HOME unless the user set UV_CACHE_DIR; pip, which copies, keeps no cache."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    if user_uv_cache:
        monkeypatch.setenv("UV_CACHE_DIR", user_uv_cache)
    else:
        monkeypatch.delenv("UV_CACHE_DIR", raising=False)

    env = _build_subprocess_env(device="cpu")

    assert env["UV_CACHE_DIR"] == (user_uv_cache or str(tmp_path / "uv_cache"))
    assert env["PIP_NO_CACHE_DIR"] == "1"


@pytest.mark.parametrize(
    "model_cache, expected",
    [
        (None, "{home}/proto_model_cache/mocktool/jax_cache"),
        ("{tmp}/shared", "{tmp}/shared/mocktool/jax_cache"),
        ("IN_ENV", "{tmp}/venv/jax_cache"),
        ("NONE", None),
    ],
)
def test_jax_compilation_cache_follows_model_cache(monkeypatch, tmp_path: Path, model_cache, expected):
    """JAX_COMPILATION_CACHE_DIR sits beside the weights in every PROTO_MODEL_CACHE mode, and is off in NONE."""
    home = tmp_path / "home"
    monkeypatch.setenv("PROTO_HOME", str(home))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv("PROTO_JAX_COMPILATION_CACHE", raising=False)
    if model_cache is None:
        monkeypatch.delenv("PROTO_MODEL_CACHE", raising=False)
    else:
        monkeypatch.setenv("PROTO_MODEL_CACHE", model_cache.format(tmp=tmp_path))

    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path / "venv", toolkit="mocktool")

    if expected is None:
        assert "JAX_COMPILATION_CACHE_DIR" not in env
    else:
        assert env["JAX_COMPILATION_CACHE_DIR"] == expected.format(home=home.resolve(), tmp=tmp_path)


def test_jax_compilation_cache_user_override_preserved(monkeypatch, tmp_path: Path):
    """A user-set JAX_COMPILATION_CACHE_DIR wins over the model-cache default."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path))
    monkeypatch.setenv("JAX_COMPILATION_CACHE_DIR", "/custom/jax")

    env = _build_subprocess_env(device="cpu", toolkit="mocktool")

    assert env["JAX_COMPILATION_CACHE_DIR"] == "/custom/jax"


@pytest.mark.parametrize("opt_out, toolkit", [(True, "mocktool"), (False, None)])
def test_jax_compilation_cache_off(monkeypatch, tmp_path: Path, opt_out, toolkit):
    """PROTO_JAX_COMPILATION_CACHE=0, or no toolkit to name the directory, leaves the cache unset."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    if opt_out:
        monkeypatch.setenv("PROTO_JAX_COMPILATION_CACHE", "0")
    else:
        monkeypatch.delenv("PROTO_JAX_COMPILATION_CACHE", raising=False)

    env = _build_subprocess_env(device="cpu", toolkit=toolkit)

    assert "JAX_COMPILATION_CACHE_DIR" not in env


def test_jax_compilation_cache_tool_opt_out(monkeypatch, tmp_path: Path):
    """An empty [set] JAX_COMPILATION_CACHE_DIR in env_vars.txt overrides the default; JAX reads empty as off."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", str(tmp_path))
    monkeypatch.delenv("JAX_COMPILATION_CACHE_DIR", raising=False)
    monkeypatch.delenv("PROTO_JAX_COMPILATION_CACHE", raising=False)
    env_vars_file = tmp_path / "env_vars.txt"
    env_vars_file.write_text("[set]\nJAX_COMPILATION_CACHE_DIR=\n")

    env = _build_subprocess_env(device="cpu", tool_env_vars=_parse_env_vars_file(env_vars_file), toolkit="mocktool")

    assert env["JAX_COMPILATION_CACHE_DIR"] == ""


@pytest.mark.parametrize("device, expect_cuda", [("cpu", False), ("cuda", True), ("mps:0", False)])
def test_path_ordering(monkeypatch, tmp_path: Path, device, expect_cuda):
    """PATH: venv/bin > (cuda if GPU) > parent PATH > system dirs."""
    monkeypatch.setenv("CONDA_PREFIX", "/opt/conda")
    monkeypatch.setenv("PATH", "/opt/conda/bin:/opt/module/bin:/usr/bin:/bin")

    env = _build_subprocess_env(device=device, tool_env_path=tmp_path)

    path_parts = env["PATH"].split(":")
    assert path_parts[0] == str(tmp_path / "bin")
    # Parent PATH entries carried over (including conda/bin from parent)
    assert "/opt/conda/bin" in path_parts
    assert "/opt/module/bin" in path_parts
    assert ("/usr/local/cuda/bin" in path_parts) == expect_cuda
    if expect_cuda:
        cuda_idx = path_parts.index("/usr/local/cuda/bin")
        conda_idx = path_parts.index("/opt/conda/bin")
        assert cuda_idx < conda_idx  # cuda/bin before parent PATH


def test_path_without_conda_prefix(monkeypatch, tmp_path: Path):
    """Without CONDA_PREFIX, no conda bin in PATH; parent PATH still carried over."""
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.setenv("PATH", "/opt/hpc/bin:/usr/bin:/bin")

    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)

    path_parts = env["PATH"].split(":")
    assert path_parts[0] == str(tmp_path / "bin")
    assert "/opt/hpc/bin" in path_parts  # parent PATH entry carried over


@pytest.mark.parametrize(
    "has_tool_env",
    [True, False],
    ids=["with_tool_env", "without_tool_env"],
)
def test_conda_prefix_and_virtual_env(monkeypatch, tmp_path: Path, has_tool_env):
    """CONDA_PREFIX/VIRTUAL_ENV point to tool env when provided, absent otherwise."""
    monkeypatch.setenv("CONDA_PREFIX", "/opt/conda")

    tool_env_path = tmp_path if has_tool_env else None
    env = _build_subprocess_env(device="cpu", tool_env_path=tool_env_path)

    if has_tool_env:
        assert env["CONDA_PREFIX"] == str(tmp_path)
        assert env["VIRTUAL_ENV"] == str(tmp_path)
    else:
        assert "CONDA_PREFIX" not in env
        assert "VIRTUAL_ENV" not in env


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_parent_ld_library_path_inherited(monkeypatch, device):
    """Parent LD_LIBRARY_PATH entries are carried over for all devices."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda-12.4/lib64:/usr/lib64:/opt/nvidia/lib64")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)

    env = _build_subprocess_env(device=device)

    ld_parts = env["LD_LIBRARY_PATH"].split(":")
    assert "/usr/local/cuda-12.4/lib64" in ld_parts
    assert "/opt/nvidia/lib64" in ld_parts
    assert "/usr/lib64" in ld_parts


@pytest.mark.parametrize(
    "conda_prefix, expect_ld",
    [("/opt/conda", "/opt/conda/lib"), (None, None)],
    ids=["with_conda", "without_conda"],
)
def test_ld_library_path_conda_auto(monkeypatch, conda_prefix, expect_ld):
    """LD_LIBRARY_PATH includes $CONDA_PREFIX/lib when set, absent otherwise (CPU)."""
    if conda_prefix:
        monkeypatch.setenv("CONDA_PREFIX", conda_prefix)
    else:
        monkeypatch.delenv("CONDA_PREFIX", raising=False)
    # Clear parent LD so we isolate the conda auto-set behavior
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    env = _build_subprocess_env(device="cpu")

    if expect_ld:
        assert env["LD_LIBRARY_PATH"] == expect_ld
    else:
        assert "LD_LIBRARY_PATH" not in env


@pytest.mark.parametrize(
    "conda_prefix, expect_conda_lib",
    [("/opt/conda", True), (None, False)],
    ids=["with_conda", "without_conda"],
)
def test_ld_library_path_via_set_directive(monkeypatch, tmp_path: Path, conda_prefix, expect_conda_lib):
    """[set] LD_LIBRARY_PATH + parent LD + conda lib (when set)."""
    if conda_prefix:
        monkeypatch.setenv("CONDA_PREFIX", conda_prefix)
    else:
        monkeypatch.delenv("CONDA_PREFIX", raising=False)
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)
    tool_env_vars = {
        "passthrough": [],
        "set": ["LD_LIBRARY_PATH=${VENV_PATH}/cuda_env/lib:${VENV_PATH}/cuda_env/lib64"],
    }
    env = _build_subprocess_env(
        device="cuda",
        tool_env_path=tmp_path,
        tool_env_vars=tool_env_vars,
    )

    ld_parts = env["LD_LIBRARY_PATH"].split(":")
    # Tool-specific paths come first
    assert ld_parts[0] == f"{tmp_path}/cuda_env/lib"
    assert ld_parts[1] == f"{tmp_path}/cuda_env/lib64"
    # Conda lib present only when CONDA_PREFIX set
    assert ("/opt/conda/lib" in ld_parts) == expect_conda_lib


def test_ld_library_path_includes_tool_env_lib(monkeypatch, tmp_path: Path):
    """Tool env's own /lib is on LD_LIBRARY_PATH, ahead of the outer conda lib.

    The auto-appended conda lib is the outer CONDA_PREFIX, not the tool env, so
    the tool's own libs (libgfortran, libgomp) reach the loader only via this.
    """
    monkeypatch.setenv("CONDA_PREFIX", "/opt/conda")
    monkeypatch.delenv("LD_LIBRARY_PATH", raising=False)

    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)

    ld_parts = env["LD_LIBRARY_PATH"].split(":")
    tool_env_lib = str(tmp_path / "lib")
    assert tool_env_lib in ld_parts
    # Tool env lib precedes the outer conda lib so the tool's own libs win.
    assert ld_parts.index(tool_env_lib) < ld_parts.index("/opt/conda/lib")


@pytest.fixture
def fresh_driver_lookup():
    """Clear the cached libcuda lookup before and after a test that fakes the host's library path.

    ``_find_driver_lib_dir`` is cached for the session. A test that runs it under a fake
    ``LD_LIBRARY_PATH`` caches "no driver" for every worker started after it, so it must not
    leave its answer behind: later [no_passthrough] workers (AlphaFold2/3, Evo 2, ProteinMPNN)
    would start without the CUDA driver.
    """
    from proto_tools.utils.persistent_worker import _find_driver_lib_dir

    _find_driver_lib_dir.cache_clear()
    yield
    _find_driver_lib_dir.cache_clear()


def test_ld_library_path_tool_env_lib_present_under_no_passthrough(monkeypatch, tmp_path: Path, fresh_driver_lookup):
    """[no_passthrough] strips host LD libs but keeps the tool env's own /lib."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda/lib64")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": ["LD_LIBRARY_PATH"]}

    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path, tool_env_vars=tool_env_vars)

    ld_parts = env.get("LD_LIBRARY_PATH", "").split(":")
    assert str(tmp_path / "lib") in ld_parts
    assert "/usr/local/cuda/lib64" not in ld_parts


def test_no_passthrough_blocks_whitelisted_var(monkeypatch):
    """[no_passthrough] also blocks whitelisted vars (e.g. HTTP_PROXY) from parent."""
    monkeypatch.setenv("HTTP_PROXY", "http://proxy:8080")
    tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": ["HTTP_PROXY"]}

    env = _build_subprocess_env(device="cpu", tool_env_vars=tool_env_vars)

    assert "HTTP_PROXY" not in env


def test_no_passthrough_blocks_parent_ld_library_path(monkeypatch, tmp_path: Path, fresh_driver_lookup):
    """[no_passthrough] LD_LIBRARY_PATH must not let parent's value leak into the subprocess."""
    monkeypatch.setenv("LD_LIBRARY_PATH", "/usr/local/cuda/lib64:/opt/nvidia/lib64")
    monkeypatch.delenv("CONDA_PREFIX", raising=False)
    tool_env_vars = {"passthrough": [], "set": [], "no_passthrough": ["LD_LIBRARY_PATH"]}

    env = _build_subprocess_env(device="cuda", tool_env_path=tmp_path, tool_env_vars=tool_env_vars)

    ld = env.get("LD_LIBRARY_PATH", "")
    assert "/usr/local/cuda/lib64" not in ld
    assert "/opt/nvidia/lib64" not in ld


@pytest.mark.parametrize(
    "has_venv, expect_torch_home",
    [(True, True), (False, False)],
    ids=["with_venv", "without_venv"],
)
def test_torch_home(monkeypatch, tmp_path: Path, has_venv, expect_torch_home):
    """TORCH_HOME = {venv}/cache/torch when venv provided (IN_ENV mode)."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "IN_ENV")
    tool_env_path = tmp_path if has_venv else None
    env = _build_subprocess_env(device="cpu", tool_env_path=tool_env_path)

    if expect_torch_home:
        assert env["TORCH_HOME"] == str(tmp_path / "cache" / "torch")
    else:
        assert "TORCH_HOME" not in env


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_xla_preallocation_disabled(device):
    """JAX preallocation is disabled on every device (DeviceManager handles GPU placement)."""
    env = _build_subprocess_env(device=device)

    assert env["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert env["XLA_PYTHON_CLIENT_ALLOCATOR"] == "platform"


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_jax_platforms_not_set_for_unpinned_workers(device):
    """Unpinned workers leave JAX_PLATFORMS unset so JAX can still reach a GPU later via device_put."""
    env = _build_subprocess_env(device=device)
    assert "JAX_PLATFORMS" not in env


def test_pinned_cpu_worker_sets_jax_platforms_cpu():
    """A pinned CPU worker hides every GPU and sets JAX_PLATFORMS=cpu so JAX initializes on CPU only."""
    env = _build_subprocess_env(device="cpu", pin_visible_devices=True)
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert env["JAX_PLATFORMS"] == "cpu"


@pytest.mark.parametrize(("parent", "hidden"), [("", "mps"), ("cuda", "cuda,mps")])
def test_pinned_cpu_worker_applies_every_kinds_hide_env(monkeypatch, parent, hidden):
    """A pinned cpu worker gets each probe's hide_env, added to the kinds its parent already hides."""
    install_fake_gpus(monkeypatch, 1, mps=1)
    monkeypatch.setenv("PROTO_HIDDEN_ACCELERATORS", parent)
    env = _build_subprocess_env(device="cpu", pin_visible_devices=True)
    assert env["PROTO_HIDDEN_ACCELERATORS"] == hidden
    assert "CUDA_DEVICE_ORDER" not in env


@pytest.mark.parametrize("pinned", [True, False])
def test_mps_worker_is_never_pinned_and_gets_no_cuda_settings(monkeypatch, pinned):
    """An mps worker has no visibility variable (pin_env is empty), and cuda's PATH entry and device order are left out."""
    install_fake_gpus(monkeypatch, 0, mps=1)
    env = _build_subprocess_env(device="mps:0", pin_visible_devices=pinned)
    assert "CUDA_VISIBLE_DEVICES" not in env
    assert "CUDA_DEVICE_ORDER" not in env
    assert "PROTO_HIDDEN_ACCELERATORS" not in env
    assert "JAX_PLATFORMS" not in env


def test_unpinned_cpu_worker_keeps_cuda_device_order():
    """An unpinned cpu worker may move onto a GPU in-process, so it numbers GPUs as nvidia-smi does."""
    assert _build_subprocess_env(device="cpu")["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID"


def test_pinned_cuda_worker_sees_only_its_physical_gpu(monkeypatch):
    install_fake_gpus(monkeypatch, 4, cuda_visible_devices="1,3")
    env = _build_subprocess_env(device="cuda:1", pin_visible_devices=True)
    assert (env["CUDA_VISIBLE_DEVICES"], env["CUDA_DEVICE_ORDER"]) == ("3", "PCI_BUS_ID")


@pytest.mark.parametrize(
    "parent_has_var",
    [True, False],
    ids=["present", "absent"],
)
def test_passthrough_vars(monkeypatch, parent_has_var):
    """Tool-specific passthrough vars appear only when set in parent env."""
    if parent_has_var:
        monkeypatch.setenv("HF_TOKEN", "secret-token")
    else:
        monkeypatch.delenv("HF_TOKEN", raising=False)
        monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
        # Prevent resolve_hf_token() from finding file-based tokens
        monkeypatch.setattr(
            "proto_tools.utils.auth.os.path.expanduser",
            lambda p: "/nonexistent" + p,
        )

    tool_env_vars = {"passthrough": ["HF_TOKEN"], "set": []}
    env = _build_subprocess_env(device="cpu", tool_env_vars=tool_env_vars)

    if parent_has_var:
        assert env["HF_TOKEN"] == "secret-token"
    else:
        assert "HF_TOKEN" not in env


@pytest.mark.parametrize(
    "set_line, var, expected_suffix",
    [
        ("MY_DATA=${VENV_PATH}/data", "MY_DATA", "/data"),
        ("FOO=bar", "FOO", None),
    ],
    ids=["interpolation", "literal"],
)
def test_set_vars(tmp_path: Path, set_line, var, expected_suffix):
    """[set] entries: interpolate ${VENV_PATH} or pass through literally."""
    tool_env_vars = {"passthrough": [], "set": [set_line]}
    env = _build_subprocess_env(
        device="cpu",
        tool_env_path=tmp_path,
        tool_env_vars=tool_env_vars,
    )

    if expected_suffix:
        assert env[var] == f"{tmp_path}{expected_suffix}"
    else:
        assert env[var] == set_line.split("=", 1)[1]


# ── env_overrides (caller-supplied final layer) ─────────────────────────────


def test_env_overrides_applied_to_subprocess_env(monkeypatch):
    """Caller-supplied env_overrides land in the built env."""
    env = _build_subprocess_env(
        device="cpu",
        env_overrides={
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "NUMEXPR_NUM_THREADS": "4",
        },
    )
    assert env["OMP_NUM_THREADS"] == "4"
    assert env["MKL_NUM_THREADS"] == "4"
    assert env["OPENBLAS_NUM_THREADS"] == "4"
    assert env["NUMEXPR_NUM_THREADS"] == "4"


def test_env_overrides_win_over_passthrough(monkeypatch):
    """env_overrides applied after _BASE_PASSTHROUGH overrides whitelisted vars."""
    monkeypatch.setenv("HOME", "/home/parent")
    env = _build_subprocess_env(device="cpu", env_overrides={"HOME": "/home/override"})
    assert env["HOME"] == "/home/override"


# ── Compute environment injection ───────────────────────────────────────────


@pytest.fixture
def _clear_compute_caches():
    """Clear LRU caches before and after each test to ensure mocks work correctly."""
    from proto_tools.utils.compute_deps import detect_compute_environment
    from proto_tools.utils.system_info import get_gpu_info

    get_gpu_info.cache_clear()
    detect_compute_environment.cache_clear()
    yield
    get_gpu_info.cache_clear()
    detect_compute_environment.cache_clear()


@pytest.mark.usefixtures("_clear_compute_caches")
def test_compute_env_vars_present_gpu(monkeypatch):
    """On GPU systems, compute env vars should be present."""
    from proto_tools.utils.system_info import GPUDevice, GPUInfo

    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version="550.127",
        cuda_version="12.4",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA A100",
                compute_capability="8.0",
                vram_gb=40.0,
            )
        ],
    )

    with monkeypatch.context() as m:
        m.setattr(
            "proto_tools.utils.system_info.get_gpu_info",
            lambda: fake_gpu_info,
        )
        env = _build_subprocess_env(device="cuda")

    # Should have all compute env vars
    assert "DETECTED_COMPUTE_PLATFORM" in env
    assert env["DETECTED_COMPUTE_PLATFORM"] == "cuda"
    assert "DETECTED_DRIVER_VERSION" in env
    assert env["DETECTED_DRIVER_VERSION"] == "550"
    assert "DETECTED_CUDA_VERSION" in env
    assert env["DETECTED_CUDA_VERSION"] == "12"
    assert "RECOMMENDED_TORCH_SPEC" in env
    assert "torch>=" in env["RECOMMENDED_TORCH_SPEC"]
    assert "RECOMMENDED_JAX_SPEC" in env
    assert "jax[cuda" in env["RECOMMENDED_JAX_SPEC"]
    assert "RECOMMENDED_JAX_VARIANT" in env
    assert env["RECOMMENDED_JAX_VARIANT"].startswith("cuda")


@pytest.mark.usefixtures("_clear_compute_caches")
def test_compute_env_vars_present_cpu(monkeypatch):
    """On CPU systems, compute env vars should be present (simplified)."""
    from proto_tools.utils.system_info import GPUInfo

    fake_gpu_info = GPUInfo(
        available=False,
        count=0,
        driver_version=None,
        cuda_version=None,
        devices=[],
    )

    with monkeypatch.context() as m:
        m.setattr(
            "proto_tools.utils.system_info.get_gpu_info",
            lambda: fake_gpu_info,
        )
        env = _build_subprocess_env(device="cpu")

    # CPU systems should have basic vars
    assert "DETECTED_COMPUTE_PLATFORM" in env
    assert env["DETECTED_COMPUTE_PLATFORM"] == "cpu"
    assert "RECOMMENDED_TORCH_SPEC" in env
    assert env["RECOMMENDED_TORCH_SPEC"] == "torch"
    assert "RECOMMENDED_JAX_SPEC" in env
    assert env["RECOMMENDED_JAX_SPEC"] == "jax"


@pytest.mark.usefixtures("_clear_compute_caches")
def test_compute_env_vars_can_be_overridden_by_tool(monkeypatch, tmp_path: Path):
    """Tool-specific env vars can override compute env recommendations."""
    from proto_tools.utils.system_info import GPUDevice, GPUInfo

    fake_gpu_info = GPUInfo(
        available=True,
        count=1,
        driver_version="550.127",
        cuda_version="12.4",
        devices=[
            GPUDevice(
                index=0,
                name="NVIDIA A100",
                compute_capability="8.0",
                vram_gb=40.0,
            )
        ],
    )

    # Tool overrides torch spec
    tool_env_vars = {
        "passthrough": [],
        "set": ["RECOMMENDED_TORCH_SPEC=torch==2.6.0"],
    }

    with monkeypatch.context() as m:
        m.setattr(
            "proto_tools.utils.system_info.get_gpu_info",
            lambda: fake_gpu_info,
        )
        env = _build_subprocess_env(
            device="cuda",
            tool_env_path=tmp_path,
            tool_env_vars=tool_env_vars,
        )

    # Tool override should win
    assert env["RECOMMENDED_TORCH_SPEC"] == "torch==2.6.0"


# ── Helper delivery ─────────────────────────────────────────────────────────


def _fake_env_with_script(tmp_path: Path, body: str) -> tuple[Path, Path]:
    """Build a fake tool env plus a script, returning ``(env_path, script_path)``."""
    fake_env = tmp_path / "fake_env"
    (fake_env / "bin").mkdir(parents=True)
    (fake_env / "bin" / "python").symlink_to(sys.executable)

    script_dir = tmp_path / "standalone"
    script_dir.mkdir()
    script_path = script_dir / "test_script.py"
    script_path.write_text(body)
    return fake_env, script_path


_REPORT_HELPERS_SCRIPT = textwrap.dedent("""\
    import standalone_helpers


    def dispatch(input_dict):
        return {"helpers_file": standalone_helpers.__file__}
    """)


def test_helpers_resolve_from_source_without_copying(tmp_path: Path):
    """Workers import the installed helpers; nothing is written next to the script."""
    fake_env, script_path = _fake_env_with_script(tmp_path, _REPORT_HELPERS_SCRIPT)

    worker = PersistentWorker(toolkit="test-tool", env_path=fake_env, script_path=script_path)
    try:
        worker.start()
        result = worker.send({})
    finally:
        worker.stop()

    resolved = Path(result["helpers_file"]).resolve()
    assert resolved.parent == _STANDALONE_HELPERS_SOURCE.resolve(), (
        f"worker imported helpers from {resolved}, expected the installed source package"
    )
    assert not (script_path.parent / "standalone_helpers").exists(), (
        "helpers must not be copied into the script's directory"
    )


def test_installed_helpers_outrank_stale_local_copy(tmp_path: Path):
    """A leftover copy next to the script must not shadow the installed package."""
    fake_env, script_path = _fake_env_with_script(tmp_path, _REPORT_HELPERS_SCRIPT)

    stale = script_path.parent / "standalone_helpers"
    stale.mkdir()
    (stale / "__init__.py").write_text("raise RuntimeError('stale helper copy was imported')\n")

    worker = PersistentWorker(toolkit="test-tool", env_path=fake_env, script_path=script_path)
    try:
        worker.start()
        result = worker.send({})
    finally:
        worker.stop()

    assert Path(result["helpers_file"]).resolve().parent == _STANDALONE_HELPERS_SOURCE.resolve()


def test_setup_script_can_source_helpers_off_path(tmp_path: Path):
    """``source standalone_helpers.sh`` resolves via PATH, with no copy in the working dir.

    Every setup.sh uses this bare, unqualified form, so this locks the one behavior the
    delivery mechanism depends on: bash searches PATH for a sourced name with no slash.
    """
    env = _build_subprocess_env("cpu")
    assert not (tmp_path / "standalone_helpers.sh").exists()

    result = subprocess.run(
        ["bash", "-c", "set -euo pipefail; source standalone_helpers.sh; type -t proto_install_pytorch"],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"sourcing helpers off PATH failed: {result.stderr}"
    assert result.stdout.strip() == "function"


# ── File-based fallback for large responses ──────────────────────────────────


def test_send_response_small_payload_uses_length_protocol():
    """Small payloads should use the PROTO_LENGTH: pipe protocol."""
    from io import StringIO

    from proto_tools.utils._worker_bootstrap import _send_response

    buf = StringIO()
    payload = '{"id":"abc","result":{"x":1}}'
    _send_response(buf, payload)

    output = buf.getvalue()
    assert output.startswith("PROTO_LENGTH:")
    header, body = output.split("\n", 1)
    assert header == f"PROTO_LENGTH:{len(payload)}"
    assert body == payload


def test_send_response_large_payload_uses_file_protocol(monkeypatch):
    """Payloads above the threshold should use the PROTO_FILE: protocol."""
    import io

    import proto_tools.utils._worker_bootstrap as _wb

    # Use a tiny threshold so we don't allocate 100MB in tests
    monkeypatch.setattr(_wb, "_FILE_FALLBACK_THRESHOLD", 1000)

    buf = io.StringIO()
    padding = "x" * 1100
    payload = json.dumps({"id": "abc", "result": {"data": padding}}, separators=(",", ":"))
    assert len(payload) > 1000

    _wb._send_response(buf, payload)

    output = buf.getvalue()
    assert output.startswith("PROTO_FILE:")
    file_path = output.strip().split(":", 1)[1]

    # File should exist with the correct content
    assert Path(file_path).exists()
    with open(file_path) as f:
        assert f.read() == payload

    # Clean up
    os.unlink(file_path)


@pytest.mark.slow
def test_file_fallback_end_to_end(tmp_path: Path):
    """End-to-end: worker returns a large payload via the PROTO_FILE: protocol."""
    # Use a tiny threshold (1KB) so we don't allocate 100MB in tests.
    # The threshold is set inside the worker subprocess via the script.
    script = tmp_path / "large_script.py"
    script.write_text(
        textwrap.dedent("""\
        import proto_tools.utils._worker_bootstrap as _wb
        _wb._FILE_FALLBACK_THRESHOLD = 1000

        def dispatch(input_dict):
            return {"data": "x" * 2000}
        """)
    )

    worker = _make_worker(script)
    try:
        result = worker.send({})
        assert "data" in result
        assert len(result["data"]) == 2000
        assert result["data"] == "x" * 2000
    finally:
        worker.stop()


# ── PROTO_MODEL_CACHE and HF_HOME ─────────────────────────────────────────────


def test_default_sets_hf_home_to_proto_model_cache(monkeypatch, tmp_path: Path):
    """Default mode sets HF_HOME to {PROTO_HOME}/proto_model_cache/huggingface/."""
    monkeypatch.delenv("PROTO_MODEL_CACHE", raising=False)
    monkeypatch.setenv("PROTO_HOME", str(tmp_path / "proto_home"))

    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_HOME"] == str(tmp_path / "proto_home" / "proto_model_cache" / "huggingface")


def test_in_env_sets_hf_home(monkeypatch, tmp_path: Path):
    """IN_ENV mode sets HF_HOME to {venv}/cache/huggingface/."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "IN_ENV")
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_HOME"] == str(tmp_path / "cache" / "huggingface")


def test_shared_path_sets_hf_home(monkeypatch, tmp_path: Path):
    """Absolute path mode sets HF_HOME to /path/huggingface/."""
    shared = str(tmp_path / "shared")
    monkeypatch.setenv("PROTO_MODEL_CACHE", shared)
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_HOME"] == str(Path(shared) / "huggingface")


def test_shared_path_overrides_torch_home(monkeypatch, tmp_path: Path):
    """Absolute path mode overrides TORCH_HOME to /path/torch/."""
    shared = str(tmp_path / "shared")
    monkeypatch.setenv("PROTO_MODEL_CACHE", shared)
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["TORCH_HOME"] == str(Path(shared) / "torch")


def test_none_mode_passes_through_hf_home(monkeypatch, tmp_path: Path):
    """NONE mode passes through parent's HF_HOME."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "NONE")
    monkeypatch.setenv("HF_HOME", "/custom/hf/cache")
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_HOME"] == "/custom/hf/cache"


def test_none_mode_no_hf_home_override(monkeypatch, tmp_path: Path):
    """NONE mode without parent HF_HOME does not set it."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "NONE")
    monkeypatch.delenv("HF_HOME", raising=False)
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert "HF_HOME" not in env


def test_proto_weights_dir_passthrough(monkeypatch):
    """PROTO_*_WEIGHTS_DIR vars are passed through to subprocess."""
    monkeypatch.setenv("PROTO_FAMPNN_WEIGHTS_DIR", "/custom/fampnn")
    monkeypatch.setenv("PROTO_ESM_IF1_WEIGHTS_DIR", "/custom/esmif")

    env = _build_subprocess_env(device="cpu")

    assert env["PROTO_FAMPNN_WEIGHTS_DIR"] == "/custom/fampnn"
    assert env["PROTO_ESM_IF1_WEIGHTS_DIR"] == "/custom/esmif"


def test_proto_weights_mode_passthrough(monkeypatch, tmp_path: Path):
    """PROTO_MODEL_CACHE is passed through to subprocess."""
    monkeypatch.setenv("PROTO_MODEL_CACHE", "/shared/weights")
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["PROTO_MODEL_CACHE"] == "/shared/weights"


def test_hf_token_resolved_from_file(monkeypatch, tmp_path: Path):
    """HF_TOKEN is set in subprocess env when token exists only as a file."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    token_file = tmp_path / "token"
    token_file.write_text("hf_test_token_from_file")
    monkeypatch.setattr(
        "proto_tools.utils.auth.os.path.expanduser",
        lambda p: str(token_file) if "huggingface/token" in p else p,
    )
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_TOKEN"] == "hf_test_token_from_file"


def test_hf_token_resolved_from_git_credentials(monkeypatch, tmp_path: Path):
    """HF_TOKEN is set in subprocess env when token exists only in git-credentials."""
    monkeypatch.setenv("PROTO_HOME", str(tmp_path))
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    git_creds = tmp_path / "git-credentials"
    git_creds.write_text("https://user:hf_git_cred_token@huggingface.co\n")
    monkeypatch.setattr(
        "proto_tools.utils.auth.os.path.expanduser",
        lambda p: (
            str(git_creds)
            if "git-credentials" in p
            else str(tmp_path / "nonexistent")
            if "huggingface/token" in p
            else p
        ),
    )
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_TOKEN"] == "hf_git_cred_token"


def test_hf_token_env_var_takes_precedence(monkeypatch, tmp_path: Path):
    """HF_TOKEN env var is passed through without file resolution."""
    monkeypatch.setenv("HF_TOKEN", "hf_from_env")
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert env["HF_TOKEN"] == "hf_from_env"


def test_hf_token_not_set_when_absent(monkeypatch, tmp_path: Path):
    """HF_TOKEN is not set when no token exists anywhere."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGING_FACE_HUB_TOKEN", raising=False)
    monkeypatch.setattr(
        "proto_tools.utils.auth.os.path.expanduser",
        lambda p: str(tmp_path / "nonexistent"),
    )
    env = _build_subprocess_env(device="cpu", tool_env_path=tmp_path)
    assert "HF_TOKEN" not in env


# ── GPU-acquisition error recovery ───────────────────────────────────────────
def _build_error_worker(error_message: str) -> PersistentWorker:
    """A worker whose next send() yields a matched error response carrying *error_message*."""
    worker = PersistentWorker(toolkit="test", env_path=Path("/fake"), script_path=Path("/fake/script.py"), device="cpu")
    proc = MagicMock()
    proc.poll.return_value = None  # alive
    worker._process = proc
    worker.stop = MagicMock()  # spy; the real stop() would killpg a mock pid
    worker._read_response = lambda request_id, timeout: {"id": request_id, "error": error_message}
    return worker


# JAX's texts are verbatim from jax.devices() with the GPU hidden (CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS=cuda).
@pytest.mark.parametrize(
    "error_message",
    [
        pytest.param(
            "Unable to initialize backend 'cuda': FAILED_PRECONDITION: No visible GPU devices. (set JAX_PLATFORMS='' to automatically choose an available backend)",
            id="jax_0.5",
        ),
        pytest.param(
            "Unable to initialize backend 'cuda': Backend 'cuda' is not in the list of known backends: ['cpu', 'tpu']. (set JAX_PLATFORMS='' to automatically choose an available backend)",
            id="jax_0.9",
        ),
        pytest.param(
            "Unable to initialize backend 'cuda': Backend 'cuda' is not in the list of known backends: ['cpu', 'tpu', 'proxy']. (set JAX_PLATFORMS='' to automatically choose an available backend)",
            id="jax_0.12",
        ),
        pytest.param(
            "CUDA_ERROR_DEVICE_UNAVAILABLE: CUDA-capable device(s) is/are busy or unavailable", id="driver_enum"
        ),
        pytest.param("CUDA-capable device(s) is/are busy or unavailable", id="driver_text"),
    ],
)
def test_send_stops_worker_on_gpu_acquisition_error(error_message):
    """A GPU context-acquisition error tears the worker down so the next dispatch cold-starts fresh."""
    worker = _build_error_worker(error_message)
    with pytest.raises(RuntimeError, match=re.escape(error_message)):
        worker.send({"op": "x"})
    worker.stop.assert_called_once()


@pytest.mark.parametrize(
    "error_message",
    [
        pytest.param("ValueError: chain 'A' not present", id="generic"),
        pytest.param("Unable to initialize backend 'tpu': No TPU found", id="other_jax_backend"),
    ],
)
def test_send_keeps_worker_alive_on_generic_error(error_message):
    """A non-GPU error response leaves the worker running (no needless restart)."""
    worker = _build_error_worker(error_message)
    with pytest.raises(RuntimeError, match=re.escape(error_message)):
        worker.send({"op": "x"})
    worker.stop.assert_not_called()


# ── Poisoned CUDA context ────────────────────────────────────────────────────
@pytest.mark.parametrize(
    "error_message",
    [
        pytest.param("torch.AcceleratorError: CUDA error: device-side assert triggered", id="torch_assert"),
        pytest.param("RuntimeError: CUDA error: an illegal memory access was encountered", id="torch_illegal_access"),
        pytest.param(
            "XlaRuntimeError: INTERNAL: external/xla/xla/stream_executor/cuda/cuda_driver.cc:1234: "
            "CUDA_ERROR_ILLEGAL_ADDRESS: an illegal memory access was encountered",
            id="xla_illegal_access",
        ),
        pytest.param("XlaRuntimeError: INTERNAL: ... CUDA_ERROR_LAUNCH_FAILED", id="xla_launch_failed"),
    ],
)
def test_send_stops_worker_on_poisoned_cuda_context(error_message: str):
    """A context-fatal fault retires the worker, whether torch or XLA reported it."""
    worker = _build_error_worker(error_message)
    with pytest.raises(RuntimeError, match="worker error"):
        worker.send({"op": "x"})
    worker.stop.assert_called_once()


@pytest.mark.parametrize(
    "error_message",
    [
        pytest.param(
            "torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 GiB", id="torch_allocator_oom"
        ),
        pytest.param("XlaRuntimeError: RESOURCE_EXHAUSTED: Out of memory while trying to allocate", id="xla_oom"),
    ],
)
def test_send_keeps_worker_alive_on_out_of_memory(error_message: str):
    """OOM is recoverable and must not retire the worker, unlike a context fault.

    Covers the allocator path both backends take. A raw-runtime exhaustion reported as
    "CUDA error: out of memory" is a known exception, documented at the signature list.
    """
    worker = _build_error_worker(error_message)
    with pytest.raises(RuntimeError, match="worker error"):
        worker.send({"op": "x"})
    worker.stop.assert_not_called()


def test_worker_is_replaced_after_a_poisoned_cuda_context(tmp_path: Path):
    """The faulting request gets its own error, the worker retires, and the next call gets a fresh one."""
    marker = tmp_path / "faulted"
    script = tmp_path / "cuda_fault_script.py"
    script.write_text(
        textwrap.dedent(f"""\
        from pathlib import Path

        _MARKER = Path({str(marker)!r})

        def dispatch(input_dict):
            if not _MARKER.exists():
                _MARKER.touch()
                raise RuntimeError("CUDA error: device-side assert triggered")
            return {{"served": True}}
        """)
    )
    worker = _make_worker(script)
    try:
        with pytest.raises(RuntimeError, match="device-side assert triggered"):
            worker.send({})
        assert not worker.alive

        assert worker.send({}) == {"served": True}
        assert worker.alive
    finally:
        worker.stop()


def test_a_debug_status_from_a_worker_reaches_the_spinner_while_proto_tools_logs_at_info():
    """The status line always updates; a status's level only decides which handlers log it."""
    seen: list[tuple[int, str, bool]] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append((record.levelno, record.getMessage(), getattr(record, "update_status", False)))

    proto_tools_logger = logging.getLogger("proto_tools")
    prior_level = proto_tools_logger.level
    capture = _Capture()
    proto_tools_logger.addHandler(capture)
    proto_tools_logger.setLevel(logging.INFO)
    try:
        parent = logging.getLogger("proto_tools.worker.test_status_level")
        for msg, update_status in (("Scoring batch 1/4", True), ("debug detail", False)):
            payload = {"level": "DEBUG", "name": "worker.inference", "msg": msg, "update_status": update_status}
            _reemit_tagged_line(parent, _TAG_PREFIX + json.dumps(payload), collections.deque())
    finally:
        proto_tools_logger.removeHandler(capture)
        proto_tools_logger.setLevel(prior_level)

    assert seen == [(logging.DEBUG, "Scoring batch 1/4", True)]
