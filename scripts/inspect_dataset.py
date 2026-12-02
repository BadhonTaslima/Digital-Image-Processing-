"""STEP 1: look at the REAL dataset before anything else.

Run:  python scripts/inspect_dataset.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config
from src.data_loader import inspect_dataset


def main():
    print("Genuine folder:", config.GENUINE_DIR)
    print("Forged  folder:", config.FORGED_DIR)
    try:
        df, info = inspect_dataset()
    except FileNotFoundError as e:
        print("\nERROR:", e)
        return
    print("\nTotal images        :", info["n_images"])
    print("Images per label    :", info["per_label"])
    print("Distinct signers    :", info["n_signers"])
    print("File formats        :", info["formats"])
    print("Channels (1=gray)   :", info["channels"])
    print("Unreadable images   :", info["unreadable"])
    print("\nImage size summary (pixels):\n", info["size_summary"].round(1))
    per = info["per_signer_counts"]
    print("\nSamples per signer (min / max):")
    for col in per.columns:
        print(f"  {col:8s}: {per[col].min()} / {per[col].max()}")
    print("\nFirst 5 rows:\n", df[["filename", "label", "signer", "sample"]].head())
    if info["skipped_filenames"]:
        print(f"\nWARNING: {len(info['skipped_filenames'])} files did not match the naming pattern, e.g.:",
              info["skipped_filenames"][:5])
    if info["signers_missing_forgeries"]:
        print("Signers without forgeries:", info["signers_missing_forgeries"])
    if per.shape[0]:
        print("\nPer-signer table (first 5 signers):\n", per.head())


if __name__ == "__main__":
    main()
