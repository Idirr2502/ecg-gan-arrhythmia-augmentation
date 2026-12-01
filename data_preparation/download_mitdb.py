"""
Download the MIT-BIH Arrhythmia Database (48 records, ~90 MB) from PhysioNet
and create the directory layout expected by the other scripts.

Run from the repository root:
    uv run python data_preparation/download_mitdb.py

Data source: https://physionet.org/content/mitdb/ (Open Data Commons Attribution License v1.0).
This helper was added for the public repository; it was not part of the thesis code.
"""

import os
import sys

import wfdb

DATA_PATH = "data/mitdb"
DIRS = ["data/mitdb", "data/processed", "outputs"]
RECORDS = [
    "100", "101", "102", "103", "104", "105", "106", "107", "108", "109",
    "111", "112", "113", "114", "115", "116", "117", "118", "119", "121",
    "122", "123", "124", "200", "201", "202", "203", "205", "207", "208",
    "209", "210", "212", "213", "214", "215", "217", "219", "220", "221",
    "222", "223", "228", "230", "231", "232", "233", "234",
]
EXTENSIONS = (".dat", ".hea", ".atr")


def missing_files():
    return [r + ext for r in RECORDS for ext in EXTENSIONS
            if not os.path.isfile(os.path.join(DATA_PATH, r + ext))]


def main():
    for d in DIRS:
        os.makedirs(d, exist_ok=True)

    if not missing_files():
        print(f"MIT-BIH already complete in {DATA_PATH} ({len(RECORDS)} records)")
        return

    print(f"Downloading MIT-BIH Arrhythmia Database to {DATA_PATH} ...")
    wfdb.dl_database("mitdb", DATA_PATH)

    missing = missing_files()
    if missing:
        sys.exit(f"Download incomplete, missing {len(missing)} files, e.g. {missing[:5]}")
    print(f"Done: {len(RECORDS)} records.")


if __name__ == "__main__":
    main()
