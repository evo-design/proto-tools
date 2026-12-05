"""A caller with no terminal still gets the worker's progress.

Modal workers publish progress records the whole time a tool runs, and a local session replays
them into its spinner. A process with no terminal has no spinner, so the same records went to a
logger and out to stderr, which nobody watching the call sees: every call was silent until it
returned, including the cold starts and multi-minute runs the tool descriptions warn about.

Supplying a consumer both redirects the records and turns streaming on, because none of the
conditions that enable it can be true in a process nobody is watching. These cover that the
switch works, and -- just as important -- that it stays off for everyone who did not ask.
"""

from __future__ import annotations

from typing import Any

from proto_tools.utils.base_config import BaseConfig


def _headless(monkeypatch) -> None:
    """Make the process look headless: no spinner, no verbosity, no queue."""
    from proto_tools.modal import client

    monkeypatch.setattr(client, "has_active_progress_bar", lambda: False)
    monkeypatch.setattr(client, "verbose_level_from_env", lambda: 0)
    monkeypatch.setattr(client, "open_progress_queue", lambda **_kwargs: None)
    monkeypatch.setattr(client, "set_substatus", lambda *_a, **_k: None)


def _record_tailer(monkeypatch) -> list[dict[str, Any]]:
    """Replace the tailer thread's target, capturing how it was called."""
    from proto_tools.modal import client

    calls: list[dict[str, Any]] = []

    def fake_stream(partition, expected_ends, stop, **kwargs):
        calls.append({"partition": partition, "expected_ends": expected_ends, **kwargs})

    monkeypatch.setattr(client, "stream_modal_progress", fake_stream)
    return calls


def test_a_consumer_turns_streaming_on_with_no_terminal(monkeypatch):
    """The load-bearing case: without this the whole path stays dark for an MCP caller.

    No spinner and verbose=0 is exactly an MCP server, and it is the combination that used to
    return before starting anything. The stamp matters as much as the thread: the partition is
    only sent to the worker when a config carries it, so an unstamped config means the worker
    publishes nothing to tail in the first place.
    """
    from proto_tools.modal import client

    _headless(monkeypatch)
    calls = _record_tailer(monkeypatch)
    config = BaseConfig(verbose=0)

    with client._live_progress([config], expected_ends=1, on_record=lambda _record: None):
        # Read inside the block: the partition is cleared again on the way out.
        stamped = config._progress_partition

    assert stamped, "config was not stamped, so the worker would publish nothing"
    assert len(calls) == 1, f"tailer was not started: {calls}"
    assert calls[0]["partition"] == stamped, "tailer listened on a different partition than the worker writes"


def test_records_reach_the_consumer_rather_than_the_local_replay(monkeypatch):
    """The consumer has to be handed down to the thread, or it tails into the local logger."""
    from proto_tools.modal import client

    _headless(monkeypatch)
    calls = _record_tailer(monkeypatch)
    sink: list[dict[str, Any]] = []

    def consume(record: dict[str, Any]) -> None:
        sink.append(record)

    with client._live_progress([BaseConfig(verbose=0)], expected_ends=1, on_record=consume):
        pass

    assert calls[0]["on_record"] is consume, "the tailer would replay locally instead of forwarding"


def test_the_cold_start_is_reported_to_the_consumer(monkeypatch):
    """The container wait is the longest silence, and it is announced before anything is tailed.

    Locally that phase goes to the spinner. A consumer replacing the replay never sees the
    spinner, so it has to be handed the same phase directly or the longest wait is the one part
    that still says nothing.
    """
    from proto_tools.modal import client

    _headless(monkeypatch)
    _record_tailer(monkeypatch)
    sink: list[dict[str, Any]] = []

    with client._live_progress([BaseConfig(verbose=0)], expected_ends=1, on_record=sink.append):
        pass

    assert sink, "the cold start was never reported"
    assert sink[0].get("m"), "the opening record carries no message"


def test_without_a_consumer_nothing_changes(monkeypatch):
    """The isolation guard: this must alter the MCP surface and nothing else.

    Everything outside the MCP calls with no consumer, so a headless, quiet, unwatched dispatch
    has to behave exactly as it did -- no thread, no stamp, no queue. Fails the moment someone
    makes streaming unconditional.
    """
    from proto_tools.modal import client

    _headless(monkeypatch)
    calls = _record_tailer(monkeypatch)
    config = BaseConfig(verbose=0)

    with client._live_progress([config], expected_ends=1):
        stamped = config._progress_partition

    assert stamped is None, "a caller that asked for nothing had its config stamped"
    assert calls == [], "a caller that asked for nothing started a tailer"
