"""Check, inside the signalp6 env, that the worker matches the upstream ``signalp6`` command line.

Runs the installed ``signalp6`` entry point on a FASTA file and the worker's prediction path on the
same sequences, for both organism groups, and compares the summary table. Prints
``SIGNALP6_CLI_PARITY_OK`` on success.
"""

import os
import re
import subprocess
import sys
import tempfile

_STANDALONE = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "proto_tools",
    "tools",
    "protein_property",
    "signalp6",
    "standalone",
)
sys.path.insert(0, _STANDALONE)

import inference  # noqa: E402

# N-termini expected to span several types: human preproinsulin, E. coli Lpp lipoprotein, a
# twin-arginine motif sequence, and human ubiquitin (no signal peptide).
_SEQUENCES = [
    "MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTRREAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQ",
    "MKATKLVLGAVILGSTLLAGCSSNAKIDQLSSDVQTLNAKVDQLSNDVNAMRSDVQAAKDDAARANQRLDNMATKYRK",
    "MSLSRRQFIQASGIALCAGAVPLKASAAGQQQPLPVPPLLESRRGQPLFMTVQRAHWSFTPGTRASVWGINGRYLGPTI",
    "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",
]


def _parse_table(path: str) -> list[tuple[str, list[float], str]]:
    """Read prediction_results.txt into (prediction, probabilities, CS column) per row."""
    rows = []
    with open(path) as handle:
        for line in handle:
            if line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            rows.append((fields[1], [float(x) for x in fields[2:-1]], fields[-1]))
    return rows


def main() -> None:
    """Compare the CLI and the worker for both organism groups."""
    package_root = inference.resolve_package_root()
    model_path = inference.resolve_model_path(package_root, "fast")
    model = inference.SignalP6Model()
    model.load(model_path, "fast")
    labels = ["OTHER", "SP", "LIPO", "TAT", "TATLIPO", "PILIN"]

    for organism in ("other", "eukarya"):
        with tempfile.TemporaryDirectory() as tmp:
            fasta = os.path.join(tmp, "in.fasta")
            with open(fasta, "w") as handle:
                handle.writelines(f">s{i}\n{seq}\n" for i, seq in enumerate(_SEQUENCES))
            out_dir = os.path.join(tmp, "out")
            subprocess.run(
                [
                    "signalp6",
                    "--fastafile",
                    fasta,
                    "--output_dir",
                    out_dir,
                    "--organism",
                    organism,
                    "--mode",
                    "fast",
                    "--format",
                    "none",
                    "--write_procs",
                    "1",
                    "--model_dir",
                    os.path.dirname(model_path),
                ],
                check=True,
                capture_output=True,
            )
            cli = _parse_table(os.path.join(out_dir, "prediction_results.txt"))

        records = model.predict(_SEQUENCES, organism, "fast", 10)
        n_types = 2 if organism == "eukarya" else 6
        for index, (record, (cli_label, cli_probs, cli_cs)) in enumerate(zip(records, cli, strict=True)):
            probs = record["global_probs"][:n_types]
            label = labels[max(range(n_types), key=lambda i: (probs[i], -i))]
            assert label == cli_label, (organism, index, label, cli_label)
            # The CLI runs in a subprocess with its own thread count (8 by default) and rounds to six
            # decimals, so probabilities agree to float noise rather than bitwise.
            assert all(abs(a - b) <= 1e-5 for a, b in zip(probs, cli_probs, strict=True)), (organism, index)
            site = record["cleavage_site"]
            if site == -1:
                assert cli_cs == "", (organism, index, cli_cs)
                continue
            match = re.fullmatch(r"CS pos: (\d+)-(\d+)\. Pr: ([0-9.]+)", cli_cs)
            assert match is not None, (organism, index, cli_cs)
            assert int(match.group(1)) == site, (organism, index, cli_cs, site)
            # The CLI prints the cleavage-site probability to four decimals.
            assert abs(float(match.group(3)) - record["cleavage_site_probability"]) <= 1e-4, (organism, index)

    print("SIGNALP6_CLI_PARITY_OK")


if __name__ == "__main__":
    main()
