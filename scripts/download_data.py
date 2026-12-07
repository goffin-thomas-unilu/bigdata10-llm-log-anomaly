"""Download and unpack the Loghub HDFS_v1 dataset into ./data.

Usage:
    python scripts/download_data.py            # download + unzip
    python scripts/download_data.py --force    # re-download

Source: Loghub (He et al., ISSRE 2023) - https://github.com/logpai/loghub
Zenodo record: https://zenodo.org/records/8196385
"""
from __future__ import annotations

import argparse
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ZIP_PATH = DATA / "HDFS_v1.zip"

EXPECTED = [
    DATA / "HDFS.log",
    DATA / "preprocessed" / "anomaly_label.csv",
    DATA / "preprocessed" / "Event_occurrence_matrix.csv",
    DATA / "preprocessed" / "Event_traces.csv",
    DATA / "preprocessed" / "HDFS.log_templates.csv",
]


def _progress(block, block_size, total):
    if total > 0:
        done = min(block * block_size, total)
        sys.stdout.write(f"\r  {done / 1e6:8.1f} / {total / 1e6:.1f} MB")
        sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="re-download even if present")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    if all(p.exists() for p in EXPECTED) and not args.force:
        print("Dataset already present, nothing to do (use --force to redo).")
        return 0

    if args.force or not ZIP_PATH.exists():
        print(f"Downloading {URL}")
        urllib.request.urlretrieve(URL, ZIP_PATH, _progress)
        print()

    print("Extracting ...")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(DATA)

    missing = [str(p.relative_to(ROOT)) for p in EXPECTED if not p.exists()]
    if missing:
        print("WARNING - expected files not found after extraction:")
        for m in missing:
            print("  -", m)
        print("The archive layout may differ; move the files so the paths above exist.")
        return 1
    print("OK. Files ready in", DATA)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
