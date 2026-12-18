"""Check that data/raw/TrafficLabelling holds the eight CIC-IDS2017 files we used.

Usage, from assignments/assignment1:  python scripts/check_data.py
"""

import hashlib
import sys
from pathlib import Path

RAW = Path("data/raw/TrafficLabelling")
# SHA-256 of the files in GeneratedLabelledFlows.zip, as downloaded in December 2026.
EXPECTED = {
    "Monday-WorkingHours.pcap_ISCX.csv": (
        "96f26aea87d513073769b48ce204c2921791149e1c6225f7db65a3fed7973820"
    ),
    "Tuesday-WorkingHours.pcap_ISCX.csv": (
        "ae9c88e10c41a8eb1ff454ae98bc513454925097d0b0b57180f94e79de445815"
    ),
    "Wednesday-workingHours.pcap_ISCX.csv": (
        "ed538e85b84181e8897dedb3d37d365982f44b27eccd67c477581a8b65f3d170"
    ),
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv": (
        "e3deaff483d18b53b100a441dff9b8919416df8876b4edcc0f0d1e4bf48397d0"
    ),
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv": (
        "d74238e054023c8bd4d8056650463cadb25c100fb0e26ebd4272c07b5c022c4b"
    ),
    "Friday-WorkingHours-Morning.pcap_ISCX.csv": (
        "c061cd98f39d8054aeaed6244a5129a20b3985983d0d022b860ae8aa07fe8d21"
    ),
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv": (
        "7e2ddaa80a5849ba629463296b6128436c161b4a32e8034bb5beae06b0c45e08"
    ),
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv": (
        "1f779b4f0d78f9225554c4de53b5a2c07912b60dcd136ee4c5c1d0d2496b7cc4"
    ),
}


def sha256(path: Path) -> str:
    """Checksum of one file, used to confirm it is the same file we used."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        # Read in 1 MB chunks so a 280 MB file never sits in memory at once.
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    """Compare every expected file with its checksum and report problems."""
    problems = 0
    for name, expected in EXPECTED.items():
        path = RAW / name
        if not path.exists():
            print(f"MISSING   {name}")
            problems += 1
        elif sha256(path) != expected:
            print(f"DIFFERENT {name}")
            problems += 1
        else:
            print(f"ok        {name}")
    print("All files match." if problems == 0 else f"{problems} problem(s); see data/README.md.")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
