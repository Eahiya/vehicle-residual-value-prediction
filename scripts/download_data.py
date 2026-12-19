"""Download the raw CarDekho used-car CSV into data/raw/ (repeatable, checksum-logged)."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import requests

URL = (
    "https://raw.githubusercontent.com/manishkr1754/CarDekho_Used_Car_Price_Prediction/"
    "main/notebooks/data/cardekho_dataset.csv"
)
ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw" / "cardekho_dataset.csv"


def main() -> int:
    DEST.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(URL, timeout=60)
    resp.raise_for_status()
    DEST.write_bytes(resp.content)
    sha = hashlib.sha256(resp.content).hexdigest()
    meta = {"url": URL, "bytes": len(resp.content), "sha256": sha}
    (ROOT / "data" / "raw" / "download_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
