"""IPknot binary download and extraction configuration.

IPknot publishes a statically linked Linux x86_64 build only. Archive structure:
ipknot-1.1.0-x86_64-linux/{ipknot,README.md}. Used by install_binary.py during env setup.
"""

import stat
import zipfile
from pathlib import Path

_VERSION = "1.1.0"

URLS = {
    ("Linux", "x86_64"): (
        f"https://github.com/satoken/ipknot/releases/download/v{_VERSION}/ipknot-{_VERSION}-x86_64-linux.zip"
    ),
}


def extract(archive_path: Path, bin_dir: Path) -> None:
    """Copy the ipknot executable out of the release zip into bin_dir."""
    member = f"ipknot-{_VERSION}-x86_64-linux/ipknot"
    dest = bin_dir / "ipknot"
    with zipfile.ZipFile(archive_path) as archive:
        dest.write_bytes(archive.read(member))
    dest.chmod(dest.stat().st_mode | stat.S_IEXEC)
    print("  Installed: ipknot")
