"""Compute (and cache) features for every dataset image, for one preprocessing pipeline."""
import time

import numpy as np
import pandas as pd

from . import config
from .data_loader import load_gray, to_gray
from .enhancement import process_from_config
from .feature_extraction import BLOCKS, extract_all


class FeatureStore:
    def __init__(self, df, blocks, masks):
        self.df = df.reset_index(drop=True)      # rows aligned with blocks / masks
        self.blocks = blocks                     # {name: (N, d) array}
        self.masks = masks                       # (N, H, W) bool

    def block_matrix(self, names, idx):
        return {n: self.blocks[n][idx] for n in names}


def build_feature_store(df, pipeline, use_cache=True, verbose=True):
    cache = config.CACHE_DIR / f"features_{pipeline}.npz"
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == df["path"].tolist():
            if verbose:
                print(f"[cache] loaded features for '{pipeline}'")
            valid = z["valid"]
            out = df.copy()
            out["valid"] = valid
            return FeatureStore(out, {b: z[b] for b in BLOCKS}, z["masks"])
    t0, n = time.time(), len(df)
    feats = {b: [] for b in BLOCKS}
    masks, valid, failed = [], [], []
    ref_dims = None
    for i, p in enumerate(df["path"]):
        try:
            steps = process_from_config(to_gray(load_gray(p)), pipeline)
            f = extract_all(steps)
            if ref_dims is None:
                ref_dims = {b: len(f[b]) for b in BLOCKS}
            for b in BLOCKS:
                feats[b].append(f[b])
            masks.append(steps["normalized_mask"])
            valid.append(True)
        except Exception as exc:                       # bad image: keep going, report at the end
            failed.append((p, str(exc)))
            valid.append(False)
            for b in BLOCKS:
                feats[b].append(None)
            masks.append(None)
        if verbose and ((i + 1) % 100 == 0 or i + 1 == n):
            print(f"  [{pipeline}] {i + 1}/{n} images  ({time.time() - t0:.0f}s)")
    if ref_dims is None:
        raise RuntimeError("No image could be processed.")
    h, w = config.CANVAS_SIZE[1], config.CANVAS_SIZE[0]
    blocks = {b: np.vstack([v if v is not None else np.zeros(ref_dims[b]) for v in feats[b]]) for b in BLOCKS}
    mk = np.stack([m if m is not None else np.zeros((h, w), bool) for m in masks])
    valid = np.array(valid)
    if failed and verbose:
        print(f"WARNING: {len(failed)} image(s) failed and are excluded:")
        for p, e in failed[:10]:
            print("   ", p, "->", e)
    np.savez_compressed(cache, paths=np.array(df["path"].tolist()), valid=valid, masks=mk, **blocks)
    out = df.copy()
    out["valid"] = valid
    return FeatureStore(out, blocks, mk)
