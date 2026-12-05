"""Dataset entries — one module per registered homology database or reference genome.

Each module defines a ``DatasetEntry`` (or a subtype such as ``MMseqs2DatabaseEntry``) and calls
``DatasetRegistry.register(ENTRY)`` at import time. Importing this package
triggers registration of every entry.
"""

# All entries below are import-for-side-effect: each module registers itself
# with DatasetRegistry at import time.
from proto_tools.databases.entries import (
    antismash_databases,  # noqa: F401
    colabfold_envdb_202108,  # noqa: F401
    commec_databases,  # noqa: F401
    grch37_ensembl_112,  # noqa: F401
    grch38_ensembl_112,  # noqa: F401
    mgnify_2022_05,  # noqa: F401
    nt_rna_2023_02_23_90_80,  # noqa: F401
    pdb_seqres_2022_09_28,  # noqa: F401
    rfam_14_9_90_80,  # noqa: F401
    rfam_15_1,  # noqa: F401
    rnacentral_active_90_80,  # noqa: F401
    small_bfd,  # noqa: F401
    tiny_test_colabfold,  # noqa: F401
    uniprot_2021_04,  # noqa: F401
    uniref30_2302,  # noqa: F401
    uniref50_2026_01,  # noqa: F401
    uniref90_2022_05,  # noqa: F401
)

__all__: list[str] = []
