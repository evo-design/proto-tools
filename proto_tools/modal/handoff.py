"""The hand-off from a CPU preprocessing container to the GPU call that runs the tool.

A hosted call whose ``preprocess`` waits on a remote service (see :mod:`proto_tools.modal.preprocess`)
runs in two stages under one id: the CPU stage's Modal call id, ``k``. The CPU stage preprocesses,
spawns the tool's GPU call with the prepared inputs, returns the GPU call's id, and exits. The
caller then waits on the GPU call.

Everything durable lives in one Modal Dict, :data:`HANDOFF_DICT`, in the workspace running the call:

- ``k``: the claim. ``"starting"`` once a CPU attempt begins spawning, ``"cancelled"`` when a host
  cancelled before any attempt claimed it. Written first-writer-wins, so only one spawn ever happens.
- ``k:gpu``: the GPU call, ``{"gpu_call_id", "at"}``, or ``{"unknown": True, "at"}`` when the spawn
  raised and it cannot be known whether a GPU call exists. Written first-writer-wins by whichever
  of the CPU stage and the GPU call gets there first.
- ``k:cancel``: set by a host's :func:`cancel`. Checked by the CPU stage after it spawns and by the
  GPU call before it runs, since cancelling the CPU call never reaches the GPU call by itself.
- ``k:attempts``: CPU attempts so far. Modal reruns a crashed input several times under the same
  call id whatever the retry policy, so the cap (:data:`MAX_ATTEMPTS`) is enforced here.
- ``k:ticket:*``: the MSA server ticket, through :class:`DictStore`, so a rerun resumes the search.

A rerun that finds the claim taken never preprocesses again. It adopts the recorded GPU call, or
waits :data:`GPU_START_GRACE_SECONDS` for one to be recorded, and otherwise reports it lost.

Every exit of the CPU stage is a plain return value: the hand-off marker under :data:`HANDOFF`, or
an outcome under :data:`OUTCOME` from :func:`outcome`. Nothing raises, so a host always reads a
result it understands, and a failure never sets off one of Modal's reruns. The store is injected
so the protocol runs without Modal; a store error is logged and read as the case that lets the
call proceed, because the Dict is bookkeeping and must not be what fails a run.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any, Literal

logger = logging.getLogger(__name__)

HANDOFF_DICT = "proto-tools-handoffs"
MAX_ATTEMPTS = 2
GPU_START_GRACE_SECONDS = 900
_POLL_SECONDS = 5.0

#: Result key carrying ``{"gpu_call_id", "at"}`` when the GPU call was started.
HANDOFF = "_proto_handoff"
#: Result key carrying ``{"kind", "message"}`` when the call ended without reaching the tool.
OUTCOME = "_proto_handoff_outcome"

_STARTING = "starting"
_CANCELLED = "cancelled"

OutcomeKind = Literal["cancelled", "crashed", "preprocess_failed", "spawn_unknown"]


def outcome(kind: OutcomeKind, message: str) -> dict[str, Any]:
    """Return the result of a call that ended without the tool producing an output."""
    return {OUTCOME: {"kind": kind, "message": message}}


def _marker(gpu: dict[str, Any]) -> dict[str, Any]:
    return {HANDOFF: {"gpu_call_id": gpu["gpu_call_id"], "at": gpu.get("at")}}


def _get(store: Any, key: str) -> Any:
    """Read ``key``, reading a store error as absent."""
    try:
        return store.get(key)
    except Exception:
        logger.warning("Could not read hand-off state %s", key, exc_info=True)
        return None


def _put_once(store: Any, key: str, value: Any) -> bool | None:
    """Write ``key`` unless it exists. Returns whether it was written, or ``None`` on a store error."""
    try:
        return bool(store.put(key, value, skip_if_exists=True))
    except Exception:
        logger.warning("Could not record hand-off state %s", key, exc_info=True)
        return None


def begin_attempt(store: Any, k: str) -> int:
    """Count one more CPU attempt at call ``k`` and return its number.

    Not atomic, which it need not be: Modal runs one input of a call at a time. A store error
    returns 1, so bookkeeping never stops a first attempt.
    """
    try:
        attempt = int(store.get(f"{k}:attempts") or 0) + 1
        store[f"{k}:attempts"] = attempt
    except Exception:
        logger.warning("Could not count preprocessing attempts for %s", k, exc_info=True)
        return 1
    return attempt


def claimed(store: Any, k: str) -> str | None:
    """Return the claim on call ``k``, or ``None`` when no attempt has claimed it (or the store failed)."""
    value = _get(store, k)
    return value if isinstance(value, str) else None


def adopt(
    store: Any, k: str, *, sleep: Callable[[float], None] = time.sleep, now: Callable[[], float] = time.time
) -> dict[str, Any]:
    """Return what an earlier attempt at call ``k`` handed off, without spawning anything.

    Waits up to :data:`GPU_START_GRACE_SECONDS` for the GPU call to be recorded, since an attempt
    that died between its claim and its record may still have started one that records itself.
    """
    deadline = now() + GPU_START_GRACE_SECONDS
    while True:
        if _get(store, k) == _CANCELLED:
            return outcome("cancelled", "The run was cancelled before the GPU stage started.")
        gpu = _get(store, f"{k}:gpu")
        if isinstance(gpu, dict) and gpu.get("unknown"):
            return outcome("spawn_unknown", "Starting the GPU stage failed, so whether it runs is unknown.")
        if isinstance(gpu, dict) and gpu.get("gpu_call_id"):
            return _marker(gpu)
        if _get(store, f"{k}:cancel"):
            return outcome("cancelled", "The run was cancelled before the GPU stage started.")
        if now() >= deadline:
            return outcome(
                "spawn_unknown",
                "Preprocessing was interrupted while starting the GPU stage, and no GPU call was recorded.",
            )
        sleep(_POLL_SECONDS)


def hand_off(
    store: Any,
    k: str,
    spawn: Callable[[], tuple[str, Callable[[], None]]],
    *,
    sleep: Callable[[float], None] = time.sleep,
    now: Callable[[], float] = time.time,
) -> dict[str, Any]:
    """Start the GPU call for ``k`` exactly once and return the hand-off marker or an outcome.

    Never raises.

    Args:
        store (Any): The hand-off Dict.
        k (str): The CPU stage's call id.
        spawn (Callable[[], tuple[str, Callable[[], None]]]): Starts the GPU call, returning its id
            and a function that cancels it.
        sleep (Callable[[float], None]): Waits between polls while adopting.
        now (Callable[[], float]): Wall clock, in epoch seconds.

    Returns:
        dict[str, Any]: ``{HANDOFF: {...}}`` or ``{OUTCOME: {...}}``.
    """
    # A failed claim write proceeds as if it won: the alternative is never starting the tool.
    if _put_once(store, k, _STARTING) is False:
        return adopt(store, k, sleep=sleep, now=now)
    try:
        call_id, cancel_call = spawn()
    except Exception as exc:
        logger.warning("Could not start the GPU stage of %s", k, exc_info=True)
        _put_once(store, f"{k}:gpu", {"unknown": True, "at": now()})
        return outcome("spawn_unknown", f"Starting the GPU stage failed: {exc}")
    gpu = {"gpu_call_id": call_id, "at": now()}
    if _put_once(store, f"{k}:gpu", gpu) is False:
        # The GPU call recorded itself first; its entry names the same call.
        recorded = _get(store, f"{k}:gpu")
        if isinstance(recorded, dict) and recorded.get("gpu_call_id"):
            gpu = recorded
    if _get(store, f"{k}:cancel"):
        try:
            cancel_call()
        except Exception:
            logger.warning("Could not cancel the GPU stage of %s", k, exc_info=True)
        return outcome("cancelled", "The run was cancelled while preprocessing.")
    return _marker(gpu)


def record_gpu_start(store: Any, k: str, own_call_id: str, *, now: Callable[[], float] = time.time) -> bool:
    """Record the GPU call starting for ``k`` and say whether it should run.

    It should not when the run was cancelled, or when the record names another outcome: a GPU
    call the CPU stage reported as unknown, or a second call for the same ``k``. A store error
    says run, since a broken Dict must not be what fails a paid-for call.

    The record is written before the cancel is read, mirroring :func:`cancel`, which writes its
    flag before reading the record. Whichever side writes second then sees the other's write.
    """
    try:
        if not store.put(f"{k}:gpu", {"gpu_call_id": own_call_id, "at": now()}, skip_if_exists=True):
            recorded = store.get(f"{k}:gpu")
            if isinstance(recorded, dict) and recorded.get("gpu_call_id") != own_call_id:
                return False
        return not (store.get(k) == _CANCELLED or store.get(f"{k}:cancel"))
    except Exception:
        logger.warning("Could not check the hand-off state of %s; running", k, exc_info=True)
        return True


def cancel(store: Any, k: str, cancel_cpu: Callable[[], None], cancel_gpu: Callable[[str], None]) -> None:
    """Cancel both stages of call ``k``. The host's side of the protocol.

    The flag goes first so that whichever stage is running sees it: the CPU stage after it spawns,
    the GPU call before it runs. Cancelling the CPU call never reaches a GPU call already started,
    so that one is cancelled by id when it is recorded.

    The CPU call is cancelled only while no attempt holds the claim. Once one does, preprocessing
    is over and the attempt is spawning, or adopting a spawn. Left alone it reads the flag and
    cancels its own GPU call, where killing it could leave a GPU call that cold-starts just to
    read the flag and exit.

    Args:
        store (Any): The hand-off Dict.
        k (str): The CPU stage's call id.
        cancel_cpu (Callable[[], None]): Cancels the CPU call.
        cancel_gpu (Callable[[str], None]): Cancels a GPU call by id.
    """
    store[f"{k}:cancel"] = True
    if store.put(k, _CANCELLED, skip_if_exists=True):
        try:
            cancel_cpu()
        except Exception:
            # It may already have finished; the GPU call still needs cancelling.
            logger.warning("Could not cancel the CPU stage of %s", k, exc_info=True)
    gpu = store.get(f"{k}:gpu")
    if isinstance(gpu, dict) and gpu.get("gpu_call_id"):
        cancel_gpu(gpu["gpu_call_id"])


class DictStore:
    """A :class:`~proto_tools.utils.resumable.ResumeStore` over the hand-off Dict, under one prefix."""

    def __init__(self, store: Any, prefix: str) -> None:
        """Store values under ``prefix`` in ``store``."""
        self._store = store
        self._prefix = prefix

    def get(self, key: str) -> str | None:
        """Return the value under ``key``, or ``None``."""
        value = self._store.get(self._prefix + key)
        return value if isinstance(value, str) else None

    def set(self, key: str, value: str) -> None:
        """Store ``value`` under ``key``."""
        self._store[self._prefix + key] = value
