"""antiSMASH 8.0 databases: Pfam 35.0, ClusterBlast 4.0, KnownClusterBlast/MIBiG 4.0 and module data.

The files ``download-antismash-databases`` from antiSMASH 8.0.4 fetches, pinned to the URLs and
SHA-256 checksums in its ``download_databases.py``. Each archive is unpacked into the directory that
script uses, then the HMM libraries are pressed and
``antismash --prepare-data`` builds the DIAMOND and BLAST indexes, so ``antismash --databases``
reads the directory exactly as if the upstream script had built it. The antiSMASH JavaScript
viewer is left out: the wrapper writes no HTML.

The build steps call ``hmmpress``, ``xz`` and ``antismash`` from the antiSMASH tool env; provision
with :func:`proto_tools.tools.gene_annotation.antismash.provision_antismash_databases`, which puts
that env on ``PATH``.
"""

from proto_tools.databases.registry import (
    BuildRecipe,
    BuildStep,
    DatasetEntry,
    DatasetRegistry,
    DownloadSpec,
)

_DL = "https://dl.secondarymetabolites.org/releases"

# filename -> (url, archive bytes, archive SHA-256, directory download_databases.py unpacks it in)
ARCHIVES: dict[str, tuple[str, int, str, str]] = {
    "Pfam-A.hmm.gz": (
        "https://ftp.ebi.ac.uk/pub/databases/Pfam/releases/Pfam35.0/Pfam-A.hmm.gz",
        293_000_230,
        "48ec2d1123c84046b00279eae1fb3d5be1b578e6221453f329d16954c89d0d35",
        "pfam/35.0",
    ),
    "Resfams.hmm.gz": (
        f"{_DL}/resfams/Resfams.hmm.gz",
        2_437_717,
        "ae1e4be5a4a4ef5f669d36daddb94020df0ec41c448a21c642bdeca43abed342",
        "resfam",
    ),
    "TIGRFam.hmm.gz": (
        f"{_DL}/tigrfam/TIGRFam.hmm.gz",
        112_512_178,
        "0747a5efa85d594cd598e67a04611328ab865e6a9401eb143fce6e93edf22bd0",
        "tigrfam",
    ),
    "mite_1.3.tar.xz": (
        f"{_DL}/mite/mite_1.3.tar.xz",
        40_648,
        "2a3e456700a720a078a00c6f3d0c9d25fb51274fa92f5e57e747cd4b3c2aa76d",
        "mite",
    ),
    "clusterblast_4.0.tar.xz": (
        f"{_DL}/clusterblast/clusterblast_4.0.tar.xz",
        751_122_196,
        "dc90a171751472d88088e12f52446c49fe0efff437d92110072151f523eb3ee3",
        ".",
    ),
    "kcb_4.0.tar.xz": (
        f"{_DL}/knownclusterblast/kcb_4.0.tar.xz",
        10_481_576,
        "80f860cf947f6b0024a0414968484ba36de321991f70a11ca87e0ec034ae3233",
        "knownclusterblast",
    ),
    "cc_mibig_4.0.tar.xz": (
        f"{_DL}/clustercompare/cc_mibig_4.0.tar.xz",
        10_768_868,
        "df009291f71d313d0e98260d1e9baae42db4efe1972d4fef502fd05355062ff5",
        "clustercompare/mibig",
    ),
    "asdb_4.0.tar.xz": (
        f"{_DL}/comparippson/asdb_4.0.tar.xz",
        411_292,
        "87796c22f5d13946222f94240e1d5896a42a7039907abce2ad858e9f83c8ac73",
        "comparippson/asdb/4.0",
    ),
    "mibig_4.0.tar.xz": (
        f"{_DL}/comparippson/mibig_4.0.tar.xz",
        1_776,
        "cadeb37aaea894bb68833d672a853c0ae515644b0faf9107a2b45becae9ff2e5",
        "comparippson/mibig/4.0",
    ),
    "signatures.tsv.xz": (
        f"{_DL}/stachelhaus/1.1/signatures.tsv.xz",
        41_984,
        "90ea6d56503be456f1919769821fec884aff95e7a7290b32a5d8761d3ecd9f98",
        "nrps_pks/stachelhaus/1.1",
    ),
    "models.tar.xz": (
        f"{_DL}/nrps_svm/2.0/models.tar.xz",
        468_784,
        "501bea0cb5048405c6bbf3e6cb05975e927117c4a080f02f452f86c0eb08c132",
        "nrps_pks/svm/2.0",
    ),
    "transATor_2023.02.23.tar.xz": (
        f"{_DL}/transATor/transATor_2023.02.23.tar.xz",
        1_465_428,
        "1e6cc5ab5aa0c70e26da47097520a49be754967f330c2857895b211e7601751c",
        "nrps_pks/transATor/2023.02.23",
    ),
}

# HMM libraries download_databases.py presses itself; --prepare-data presses the rest.
_PRESSED = ("pfam/35.0/Pfam-A.hmm", "resfam/Resfams.hmm", "tigrfam/TIGRFam.hmm")


def _unpack_step(filename: str, directory: str) -> BuildStep:
    # Archives are left in place until the last step, so a failed build can be re-run without downloading again.
    if filename.endswith(".tar.xz"):
        unpack = f"xz -dc {filename} | tar -xf - -C {directory}"
    elif filename.endswith(".gz"):
        unpack = f"gzip -dc {filename} > {directory}/{filename.removesuffix('.gz')}"
    else:
        unpack = f"xz -dc {filename} > {directory}/{filename.removesuffix('.xz')}"
    return BuildStep(
        command=["sh", "-c", f"mkdir -p {directory} && {unpack}"], description=f"Unpack {filename} into {directory}"
    )


ENTRY = DatasetEntry(
    name="antismash-databases",
    molecule_type="dna",
    display_name="antiSMASH 8.0 databases (Pfam 35.0, ClusterBlast 4.0, MIBiG 4.0)",
    description="Pfam, ClusterBlast, KnownClusterBlast (MIBiG) and module data for antiSMASH 8.0.",
    citation_doi="10.1093/nar/gkaf334",
    downloads=[
        DownloadSpec(url=url, filename=filename, expected_bytes=size, sha256=sha256)
        for filename, (url, size, sha256, _) in ARCHIVES.items()
    ],
    total_download_bytes=sum(size for _, size, _, _ in ARCHIVES.values()),
    total_disk_bytes=10_000_000_000,
    build=BuildRecipe(
        steps=[
            *(_unpack_step(filename, directory) for filename, (_, _, _, directory) in ARCHIVES.items()),
            *(BuildStep(command=["hmmpress", "-f", hmm], description=f"Press {hmm}") for hmm in _PRESSED),
            BuildStep(
                # nproc honors OMP_NUM_THREADS, which launchers often pin to 1; unset it to count usable CPUs.
                command=[
                    "sh",
                    "-c",
                    'antismash --prepare-data --databases "$PWD" -c "$(env -u OMP_NUM_THREADS -u OMP_THREAD_LIMIT nproc)"',
                ],
                description="Build the DIAMOND and BLAST indexes with antismash --prepare-data",
            ),
            BuildStep(command=["rm", "-f", *ARCHIVES], description="Remove the unpacked archives"),
        ],
        output_files=[
            *(f"{hmm}.h3m" for hmm in _PRESSED),
            "clusterblast/proteins.dmnd",
            "knownclusterblast/4.0/proteins.dmnd",
            "clustercompare/mibig/4.0/proteins.dmnd",
            "mite/1.3/mite.fasta",
            "nrps_pks/stachelhaus/1.1/signatures.tsv",
            "nrps_pks/svm/2.0/checksums.json",
            "nrps_pks/transATor/2023.02.23/transATor.hmm",
        ],
    ),
)

DatasetRegistry.register(ENTRY)
