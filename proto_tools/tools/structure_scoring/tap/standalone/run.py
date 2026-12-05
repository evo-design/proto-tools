"""Therapeutic Antibody Profiler (TAP) worker."""

import contextlib
import json
import os
import sys
import tempfile
from typing import Any

from standalone_helpers import StatusCounter, get_logger

logger = get_logger(__name__)

HEAVY_CDRS = ("cdrh1", "cdrh2", "cdrh3")
LIGHT_CDRS = ("cdrl1", "cdrl2", "cdrl3")
# TAP's output directory layout; profile_sequence writes into these relative to the cwd.
TAP_SUBDIRS = ("Outputs", "Raw_Model_Outputs", "Final_Models")
FLAG_NAMES = {"L": "total_cdr_length", "PSH": "psh", "PPC": "ppc", "PNC": "pnc", "SFvCSP": "sfvcsp"}


def summarize(result: dict[str, Any], scale: int) -> dict[str, Any]:
    """Reduce TAP's per-antibody dictionary to the guideline metrics, flags and IMGT CDRs."""
    charge = result["Hydrophobicity and Charge"][scale]
    return {
        "total_cdr_length": int(result["Total CDR Length"]),
        "cdrh3_length": int(result["H3 Length"]),
        "psh": float(charge["Patch_Hydrophob_CDR"]),
        "ppc": float(charge["Patch_Pos_Charge_CDR"]),
        "pnc": float(charge["Patch_Neg_Charge_CDR"]),
        "sfvcsp": float(charge["Net Heavy Fv Charge"] * charge["Net Light Fv Charge"]),
        "flags": {FLAG_NAMES[key]: flag for key, flag in result["Flags"].items()},
        "heavy_cdrs": {cdr: result["HCDRs"]["imgt"][cdr] for cdr in HEAVY_CDRS},
        "light_cdrs": {cdr: result["LCDRs"]["imgt"][cdr] for cdr in LIGHT_CDRS},
    }


def _profile_one(heavy: str, light: str, scale: int) -> dict[str, Any] | None:
    """Run TAP's own per-antibody pipeline in a fresh output directory."""
    from tap_developability.cli import profile_sequence  # type: ignore[import-not-found]

    with tempfile.TemporaryDirectory(prefix="tap_") as workdir:
        for name in TAP_SUBDIRS:
            os.mkdir(os.path.join(workdir, name))
        cwd = os.getcwd()
        os.chdir(workdir)
        try:
            # TAP prints progress on stdout, which carries the worker protocol; send it to stderr.
            with contextlib.redirect_stdout(sys.stderr):
                result: dict[str, Any] | None = profile_sequence("Fv1_H", heavy, "Fv1_L", light, scale, workdir, False)
                return result
        finally:
            os.chdir(cwd)


def profile(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Profile each (VH, VL) pair with TAP."""
    scale = input_dict["hydrophobicity_scale"]
    results = []
    pairs = input_dict["antibodies"]
    for index, (heavy, light) in enumerate(StatusCounter(logger, "Profiling antibody %d/%d", pairs)):
        result = _profile_one(heavy, light, scale)
        if not result:
            raise RuntimeError(
                f"tap: TAP could not profile antibody {index} (ANARCI numbering or ABodyBuilder2 modelling "
                "failed; see the worker log above)"
            )
        results.append(summarize(result, scale))
    return {"results": results}


def dispatch(input_dict: dict[str, Any]) -> dict[str, Any]:
    """Entry point for persistent-worker and one-shot execution."""
    operation = input_dict.get("operation")
    if operation == "profile":
        return profile(input_dict)
    raise ValueError(f"tap: unknown operation {operation!r}")


def to_device(device: str) -> dict[str, Any]:
    """TAP runs ABodyBuilder2 and its OpenMM refinement on CPU; nothing to move."""
    return {"success": True, "device": device, "note": "CPU tool"}


def get_memory_stats() -> dict[str, Any]:
    """Report that the worker uses no GPU memory."""
    return {"available": False, "framework": "cpu", "note": "CPU tool"}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"tap: usage: {sys.argv[0]} <input_json_path> <output_json_path>", file=sys.stderr)
        sys.exit(1)

    with open(sys.argv[1]) as f:
        input_data = json.load(f)

    output_data = dispatch(input_data)

    with open(sys.argv[2], "w") as f:
        json.dump(output_data, f)
