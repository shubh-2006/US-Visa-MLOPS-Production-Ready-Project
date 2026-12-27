"""Reproduce the split manifest from the original EasyVisa CSV.

Do not use this to replace the frozen benchmark with different data.
"""

import argparse
import hashlib
from pathlib import Path

import pandas as pd

from us_visa.utils.dataset_contract import make_manifest, read_schema, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", default="notebook/EasyVisa.csv")
    parser.add_argument("--output", required=True, help="Must be a new file; no overwriting.")
    args = parser.parse_args()
    csv_path, output = Path(args.csv), Path(args.output)
    if output.exists():
        parser.error("Refusing to overwrite an existing manifest.")
    frame = pd.read_csv(csv_path)
    manifest = make_manifest(
        frame, read_schema(), hashlib.sha256(csv_path.read_bytes()).hexdigest()
    )
    write_json(output, manifest)
    print("Manifest:", output)
    print("Counts:", manifest["counts"])
    print("Fingerprint:", manifest["canonical_sha256"])


if __name__ == "__main__":
    main()
