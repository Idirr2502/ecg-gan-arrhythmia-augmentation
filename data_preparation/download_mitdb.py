"""
Download the MIT-BIH Arrhythmia Database (48 records, ~100 MB) from PhysioNet
and create the directory layout expected by the other scripts.

Run from the repository root:
    uv run python data_preparation/download_mitdb.py

Data source: https://physionet.org/content/mitdb/ (Open Data Commons Attribution License v1.0).
This helper was added for the public repository; it was not part of the thesis code.
"""

import os

import wfdb

DATA_PATH = "data/mitdb"
DIRS = ["data/mitdb", "data/processed", "outputs"]


def main():
    for d in DIRS:
        os.makedirs(d, exist_ok=True)

    if os.path.exists(os.path.join(DATA_PATH, "234.dat")):
        print(f"MIT-BIH already present in {DATA_PATH}")
        return

    print(f"Downloading MIT-BIH Arrhythmia Database to {DATA_PATH} ...")
    wfdb.dl_database("mitdb", DATA_PATH)
    print("Done.")


if __name__ == "__main__":
    main()
