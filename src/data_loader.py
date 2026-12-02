"""Dataset loader for CEDAR-style folders.

It never assumes how many signers/samples exist: it scans the folders,
parses <label>_<signer>_<sample>.<ext>, and builds a table.
"""
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from . import config


def parse_filename(path):
    """Return (signer_id, sample_id) from a filename, or None if it does not match."""
    m = re.match(config.FILENAME_REGEX, Path(path).stem)
    if not m:
        return None
    return int(m.group("signer")), int(m.group("sample"))


def scan_folder(folder, label):
    rows, skipped = [], []
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")
    for p in sorted(folder.iterdir()):
        if not p.is_file() or p.suffix.lower() not in config.IMAGE_EXTENSIONS:
            continue
        parsed = parse_filename(p)
        if parsed is None:
            skipped.append(p.name)
            continue
        rows.append({"path": str(p), "filename": p.name, "label": label,
                     "signer": parsed[0], "sample": parsed[1]})
    return rows, skipped


def build_index():
    """Scan genuine + forged folders. Returns (DataFrame, skipped_filenames)."""
    g, sg = scan_folder(config.GENUINE_DIR, "genuine")
    f, sf = scan_folder(config.FORGED_DIR, "forged")
    df = pd.DataFrame(g + f)
    if df.empty:
        raise FileNotFoundError(
            f"No images found. Put the dataset in:\n  {config.GENUINE_DIR}\n  {config.FORGED_DIR}")
    df = df.sort_values(["signer", "label", "sample"]).reset_index(drop=True)
    return df, sg + sf


def load_gray(path_or_bytes):
    """Load an image (path or uploaded bytes) as uint8 grayscale. Raises ValueError if invalid."""
    if isinstance(path_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(path_or_bytes, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    else:
        img = cv2.imread(str(path_or_bytes), cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        raise ValueError("Could not read the image. Upload a valid PNG/JPG/BMP/TIF file.")
    return img


def to_gray(img):
    """RGB/RGBA/gray -> uint8 grayscale (transparent pixels become white)."""
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32)
        img = (rgb * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)


def inspect_dataset():
    """Facts about the real dataset: counts, sizes, formats, odd filenames."""
    df, skipped = build_index()
    info = {"n_images": len(df), "skipped_filenames": skipped}
    info["per_label"] = df.groupby("label").size().to_dict()
    info["n_signers"] = int(df["signer"].nunique())
    per = df.groupby(["signer", "label"]).size().unstack(fill_value=0)
    info["per_signer_counts"] = per
    sizes, formats = [], {}
    for p in df["path"]:
        formats[Path(p).suffix.lower()] = formats.get(Path(p).suffix.lower(), 0) + 1
        img = cv2.imread(p, cv2.IMREAD_UNCHANGED)
        if img is None:
            sizes.append((None, None, None))
        else:
            ch = 1 if img.ndim == 2 else img.shape[2]
            sizes.append((img.shape[1], img.shape[0], ch))
    s = pd.DataFrame(sizes, columns=["width", "height", "channels"])
    info["formats"] = formats
    info["unreadable"] = int(s["width"].isna().sum())
    info["size_summary"] = s.describe().loc[["min", "mean", "max"]]
    info["channels"] = s["channels"].value_counts(dropna=True).to_dict()
    info["signers_missing_forgeries"] = per.index[per.get("forged", 0) == 0].tolist() if "forged" in per else list(per.index)
    return df, info
