"""``local_only`` and the deployment map must not disagree about what can run remotely.

``local_only`` is the declaration that a tool must never have a deployment. ``in_process`` says
only where a tool's computation happens: in the main process, with no GPU and no standalone
environment. An in_process tool whose work is someone else's API, or too cheap to be worth a
container, is local_only. One that computes is deployed, in the app shared by such tools.

The rules enforced here run in both directions: a local_only tool must have no deployment, and
a tool that is not local_only must have one.
"""

from __future__ import annotations

from pathlib import Path

import proto_tools
from proto_tools.tools import ToolRegistry, ToolSpec

MOCK_TOOLKITS_DIR = Path(proto_tools.__file__).resolve().parent / "tools" / "testing"


def real_tools() -> list[ToolSpec]:
    """Registered tools, minus the mock toolkits a fixture imports into the session part-way through.

    ``proto_tools.tools.testing`` holds stand-ins used to exercise the runtime itself. They are
    registered only once some test imports them, so they are absent from a plain registry listing
    and present during a full run. Neither is a deployment question.
    """
    return [
        spec for spec in ToolRegistry.list_all() if MOCK_TOOLKITS_DIR not in Path(spec.source_file).resolve().parents
    ]


# Tools we deliberately do not host, though nothing stops them running remotely. This is a
# statement about our own deployment, not about the tool: a caller with their own Modal workspace
# can still deploy one, which is why these are not local_only.
EXCEPTIONS: dict[str, str] = {
    "abodybuilder2-prediction": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "akitav2-predict": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "antismash-regions": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "aparent2-cleavage": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "biophi-oasis-humanness": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "biophi-sapiens-humanize": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "cctyper-loci": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "chrombpnet-accessibility": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "chrombpnet-bpnet": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "clean-predict": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "commec-screen": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "crispron-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deep-nuclease-ascpf1": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deep-nuclease-spcas9": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deepfri-sequence": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deepsilencer-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deepstabp-predict": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deepstarr-embryo-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deepstarr-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "deeptmhmm-topology": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "defensefinder-systems": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "dream-legnet-yeast": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "eternafold-prediction": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "grace-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "infernal-cmscan": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "infernal-cmsearch": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "ipknot-prediction": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "jores_cnn-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "legnet_lentimpra-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "metapredict-disorder": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "nanobodybuilder2-prediction": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "nucleo-prediction": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "optimus-5prime-mrl": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "ostir": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "plannotate-annotate": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "probound-affinity": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "rebeca-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "reglm-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "ribonanzanet-reactivity": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "ribonanzanet2-reactivity": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "ribonanzanet2-secondary-structure": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "s4pred-secondary-structure": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "saluki-half-life": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "sapiens-rbs-score": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "spurs-ddg": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "tap-developability": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "temstapro-predict": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "thermompnn-ddg": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "toehold-angenentmari": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "toehold-valeri": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "transtermhp": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
    "trnascan-se-scan": "Modal deployment not yet added (2026-12 oracle batch; local Sherlock use only so far).",
}


def test_local_only_tools_have_no_deployment() -> None:
    """A tool that declares it can never run remotely must not be in the dispatch table."""
    deployed = sorted(spec.key for spec in ToolRegistry.list_all() if spec.local_only and spec.has_deployment)
    assert not deployed, (
        f"Tools declare local_only but are in TOOL_MAP: {deployed}. Either remove the deployment "
        f"(delete its service and manifest entries, then regenerate the tool map) or drop the "
        f"local_only declaration if the tool really can run remotely."
    )


def test_every_remotely_runnable_tool_has_a_deployment() -> None:
    """A tool that does not declare local_only must be reachable in the dispatch table.

    Nothing else notices a missing deployment. The tool registers, runs in process, and passes
    its own tests, while ``device="modal"`` and every hosted caller have nowhere to send it.
    Twelve gradient tools accumulated that way before anyone looked.

    A tool that must never run remotely says so with ``local_only``. One we simply choose not to
    host belongs in ``EXCEPTIONS``, which keeps that choice deliberate and visible.
    """
    missing = sorted(
        spec.key
        for spec in real_tools()
        if not spec.local_only and not spec.has_deployment and spec.key not in EXCEPTIONS
    )
    assert not missing, (
        f"Registered tools have no Modal deployment: {missing}. Add a method to the toolkit's "
        f"service and regenerate the tool map (scripts/generate_tool_map.py), declare local_only "
        f"if the tool must never run remotely, or add it to EXCEPTIONS with the reason."
    )


def test_deployment_exceptions_are_still_exceptions() -> None:
    """A tool we exempt from hosting must still be registered, and still be undeployed."""
    deployed = sorted(key for key in EXCEPTIONS if ToolRegistry.get(key).has_deployment)
    assert not deployed, f"EXCEPTIONS entries now have deployments and must be removed: {deployed}."

    registered = {spec.key for spec in real_tools()}
    unregistered = sorted(key for key in EXCEPTIONS if key not in registered)
    assert not unregistered, f"EXCEPTIONS names tools that no longer exist: {unregistered}."


def test_deployed_in_process_tools_share_one_app() -> None:
    """An in_process tool needs only proto-tools, so it joins the shared app rather than adding its own."""
    from proto_tools.modal.manifest import get_app_name_for_service
    from proto_tools.modal.tool_map import TOOL_MAP

    shared = get_app_name_for_service("InProcessService")
    elsewhere = sorted(
        f"{spec.key} ({TOOL_MAP[spec.key].app})"
        for spec in ToolRegistry.list_all()
        if spec.in_process and spec.has_deployment and TOOL_MAP[spec.key].app != shared
    )
    assert not elsewhere, (
        f"Deployed in_process tools outside {shared}: {elsewhere}. Add a method to InProcessService "
        f"instead of a new service."
    )
