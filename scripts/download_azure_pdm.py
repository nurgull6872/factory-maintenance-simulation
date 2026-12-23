"""Download the Microsoft Azure Predictive Maintenance sample data.

The original Azure blob location is no longer online, so the files are fetched
from a public GitHub mirror of the Microsoft case study. They are written to
data/raw/azure_pdm/, which is git-ignored: the data is not redistributed here.

    uv run python scripts/download_azure_pdm.py
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

MIRROR = (
    "https://raw.githubusercontent.com/ashishpatel26/"
    "predictive_maintenance_using_machine-learning_microsoft_casestudy/master/data/"
)
FILES = ("PdM_failures.csv", "PdM_maint.csv", "PdM_machines.csv")
TARGET = Path(__file__).resolve().parents[1] / "data" / "raw" / "azure_pdm"


def main() -> int:
    TARGET.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        dest = TARGET / name
        if dest.exists():
            print(f"exists  {dest.relative_to(TARGET.parents[2])}")
            continue
        with urllib.request.urlopen(MIRROR + name, timeout=60) as resp:
            data = resp.read()
        if not data.startswith(b'"'):
            print(f"unexpected content for {name}", file=sys.stderr)
            return 1
        dest.write_bytes(data)
        print(f"saved   {dest.relative_to(TARGET.parents[2])} ({len(data):,} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
