"""proto_tools/utils/outage.py.

Declare upstream service outages for a tool or a specific mode of it. Matching calls fail before
dispatch with :class:`OutageError`.

Checks run at entry points (the ``@tool`` wrapper, MCP, hosted API) and are skipped inside Modal
workers via :func:`~proto_tools.utils.entry_checks.entry_checks_skipped` so containers don't drop
caller overrides or trigger retries on deterministic refusals.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable, Iterable
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, model_validator

from proto_tools.utils.entry_checks import entry_checks_are_skipped

logger = logging.getLogger(__name__)

IGNORE_OUTAGES_ENV_VAR = "PROTO_IGNORE_OUTAGES"


class Outage(BaseModel):
    """An upstream outage affecting a tool, or the calls that reach one mode of it.

    Attributes:
        reason (str): What is down, in the upstream's terms.
        since (date): When the outage began.
        tracking_url (str): Where its status is tracked (upstream issue or status page).
        affects (str | None): Label for the affected mode (e.g. ``"include_msa"``);
            ``None`` when the whole tool is down.
        when (Callable[[Any, Any], bool] | None): Given ``(inputs, config)``, whether a call
            reaches the affected mode. Requires ``affects``; never serialized, so an outage
            rebuilt from a dump carries the label without it and matches nothing.
    """

    reason: str = Field(title="Reason", description="What is down, in the upstream's terms")
    since: date = Field(title="Since", description="When the outage began")
    tracking_url: str = Field(title="Tracking URL", description="Upstream issue or status page tracking the outage")
    affects: str | None = Field(
        default=None, title="Affects", description="Affected mode of the tool; None when the whole tool is down"
    )
    when: Callable[[Any, Any], bool] | None = Field(
        default=None,
        exclude=True,
        title="When",
        description="Given (inputs, config), whether a call reaches the affected mode",
    )

    @model_validator(mode="after")
    def _predicate_is_labelled(self) -> Outage:
        """Require ``affects`` with ``when``, so a catalogue can name the mode a predicate tests.

        A label without a predicate is allowed because ``when`` is excluded from dumps,
        and the dumped model must still load.
        ``tests/style_consistency_tests/test_outage_declarations.py`` catches declarations
        that are missing their predicate.
        """
        if self.when is not None and self.affects is None:
            raise ValueError("Outage.when requires Outage.affects")
        return self

    def describe(self) -> str:
        """Return a one-line description for error messages, MCP notes, and the CLI."""
        scope = f"affects {self.affects}" if self.affects else "affects every call"
        return f"{self.reason} (since {self.since.isoformat()}; {scope}). Tracking: {self.tracking_url}"


class OutageError(ValueError):
    """Raised before dispatch when a call matches a declared upstream outage.

    A ``ValueError``, like pydantic's ``ValidationError``: the request cannot be served as asked,
    and it is refused before anything is built or started.

    Attributes:
        tool_key (str): Registry key of the refused tool.
        outage (Outage): The outage the call matched.
    """

    def __init__(self, tool_key: str, outage: Outage):
        """Initialize OutageError."""
        self.tool_key = tool_key
        self.outage = outage
        super().__init__(f"{tool_key}: {outage.describe()}. Set {IGNORE_OUTAGES_ENV_VAR}=1 to try anyway.")

    def __reduce__(self) -> tuple[type[OutageError], tuple[str, Outage]]:
        """Pickle with the outage rebuilt from its dump, since the ``when`` predicate cannot be pickled."""
        return type(self), (self.tool_key, Outage(**self.outage.model_dump()))


def _reaches(tool_key: str, outage: Outage, inputs: Any, config: Any) -> bool:
    """Check whether a call is affected by the outage.

    Log predicate errors and treat the call as unaffected. A broken declaration
    should not block a call the tool could serve. If the upstream is still down,
    the call will fail with the upstream's error.
    """
    if outage.affects is None:
        return True
    if outage.when is None:
        return False
    try:
        return bool(outage.when(inputs, config))
    except Exception:
        logger.exception(
            "Tool %s: outage predicate raised; treating the call as unaffected (%s)", tool_key, outage.affects
        )
        return False


def active_outage(tool_key: str, outages: Iterable[Outage], inputs: Any, config: Any) -> Outage | None:
    """Return the first declared outage matching this call, or ``None``.

    Skipped inside :func:`~proto_tools.utils.entry_checks.entry_checks_skipped`. Setting
    ``PROTO_IGNORE_OUTAGES=1`` logs a warning and returns ``None`` so callers can probe recovery.

    Args:
        tool_key (str): Registry key used in warning logs.
        outages (Iterable[Outage]): Declared outages for the tool.
        inputs (Any): Call inputs.
        config (Any): Call config.

    Returns:
        Outage | None: The first matching outage, or ``None`` if none matches or outages are ignored.
    """
    if entry_checks_are_skipped():
        return None
    # Find the first matching outage, then honor any caller override.
    matched = next((o for o in outages if _reaches(tool_key, o, inputs, config)), None)
    if matched is not None and os.environ.get(IGNORE_OUTAGES_ENV_VAR) == "1":
        logger.warning(
            "Tool %s: ignoring declared outage (%s=1): %s", tool_key, IGNORE_OUTAGES_ENV_VAR, matched.describe()
        )
        return None
    return matched
