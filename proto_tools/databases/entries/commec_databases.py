"""Common Mechanism (commec) screening databases: biorisk 1.3, control_lists 1.1, best_match 1.0, low_concern 1.1.

The IBBIS-hosted archives that ``commec setup`` fetches, pinned to the revisions the
``latest`` manifest of https://databases.commec.io named on 2026-12-04. Each archive is
extracted into its component folder, and a ``manifest.json`` with the same content
``commec setup`` writes records the revision, so ``commec screen -d`` reads the
directory exactly as if ``commec setup`` had built it.
"""

from proto_tools.databases.registry import (
    BuildRecipe,
    BuildStep,
    DatasetEntry,
    DatasetRegistry,
    DownloadSpec,
)

_BASE_URL = "https://databases.commec.io"

# component -> (revision, archive bytes, archive SHA-256 published beside it as <archive>.sha256)
COMPONENTS: dict[str, tuple[str, int, str]] = {
    "biorisk": ("1.3", 468_869_301, "aaaea5a36d8f81afd3a080100da54fd355ca3009bf693311b895763e53020469"),
    "control_lists": ("1.1", 8_211_376, "b6d04e67cb9ddb57560fff2005071c30579c24b787cda495a8214929e92e6707"),
    "best_match": ("1.0", 6_531_143_938, "285986aca6e2ae2cd6a0bf6ea0c09eeb68f703a1dc35cba016c1b46c779cff70"),
    "low_concern": ("1.1", 107_874_369, "2fa92fb29ceb3333e2344195811b9e9a16f1112963cf003cc2a2600d8994011d"),
}


def _extract_step(component: str, revision: str) -> BuildStep:
    manifest = f'{{"component": "{component}", "revision": "{revision}"}}'
    script = (
        f"rm -rf {component} && mkdir {component} && "
        f"zstd -dc {component}.tar.zst | tar -xf - -C {component} && "
        f"printf '%s\\n' '{manifest}' > {component}/manifest.json && rm -f {component}.tar.zst"
    )
    return BuildStep(command=["sh", "-c", script], description=f"Extract commec {component} {revision}")


ENTRY = DatasetEntry(
    name="commec-databases",
    molecule_type="dna",
    display_name="Common Mechanism databases (biorisk 1.3, best_match 1.0)",
    description="IBBIS Common Mechanism biorisk, best-match, low-concern and control-list databases.",
    citation_doi=None,
    downloads=[
        DownloadSpec(
            url=f"{_BASE_URL}/{component}/{revision}/{component}.tar.zst",
            filename=f"{component}.tar.zst",
            expected_bytes=size,
            sha256=sha256,
        )
        for component, (revision, size, sha256) in COMPONENTS.items()
    ],
    total_download_bytes=sum(size for _, size, _ in COMPONENTS.values()),
    total_disk_bytes=39_000_000_000,
    build=BuildRecipe(
        steps=[_extract_step(component, revision) for component, (revision, _, _) in COMPONENTS.items()],
        output_files=[f"{component}/manifest.json" for component in COMPONENTS],
    ),
)

DatasetRegistry.register(ENTRY)
