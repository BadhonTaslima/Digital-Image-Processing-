"""Distance-based verification (version 1: no trained classifier).

Keeping this file separate from feature_extraction.py means an SVM / KNN can be added later
by writing a new class with the same `score(...)` interface.
"""
from dataclasses import dataclass

import numpy as np

from . import similarity as sim
from .feature_extraction import BLOCKS

FEATURE_SETS = {
    "Shape only": ["shape"],
    "HOG only": ["hog"],
    "Texture only": ["texture"],
    "Stroke only": ["stroke"],
    "Shape + HOG": ["shape", "hog"],
    "Shape + Stroke": ["shape", "stroke"],
    "HOG + Stroke": ["hog", "stroke"],
    "Combined (all)": ["shape", "hog", "texture", "stroke"],
}


class BlockScaler:
    """Z-score each feature, then divide by sqrt(block dimension) so that every block has
    the same total influence (otherwise HOG's thousands of numbers would drown the 13 shape numbers)."""

    def fit(self, block_matrices):
        self.mean, self.std = {}, {}
        for b, X in block_matrices.items():
            s = X.std(axis=0)
            floor = max(0.5 * float(np.median(s[s > 0])) if np.any(s > 0) else 1.0, 1e-8)
            self.mean[b], self.std[b] = X.mean(axis=0), np.maximum(s, floor)
        return self

    def transform(self, block_matrix, names):
        parts = []
        for b in names:
            X = block_matrix[b]
            parts.append((X - self.mean[b]) / self.std[b] / np.sqrt(X.shape[1]))
        return np.hstack(parts)


def aggregate(dists, how="mean"):
    return float(np.min(dists)) if how == "min" else float(np.mean(dists))


def reference_spread(D_ref):
    """Mean distance between different reference signatures = how much this signer varies naturally."""
    n = D_ref.shape[0]
    return float(D_ref[np.triu_indices(n, 1)].mean()) if n > 1 else 1.0


def trial_scores(refs_repr, query_repr, metric, aggregation="mean", normalize=True):
    """refs_repr / query_repr = feature matrices (or soft masks for SSIM).
    Returns (score per query, raw distance matrix queries x refs)."""
    if metric == "ssim":
        D = sim.ssim_distance_matrix(query_repr, refs_repr)
        Dr = sim.ssim_distance_matrix(refs_repr, refs_repr)
    else:
        D = sim.vector_distance_matrix(query_repr, refs_repr, metric)
        Dr = sim.vector_distance_matrix(refs_repr, refs_repr, metric)
    agg = D.min(axis=1) if aggregation == "min" else D.mean(axis=1)
    if normalize:
        agg = agg / max(reference_spread(Dr), 1e-9)       # writer-dependent normalisation (uses references only)
    return agg, D


@dataclass
class Decision:
    scores: list
    best_ref: int
    aggregated: float
    threshold: float
    genuine: bool
    label: str


def decide(distances, spread, threshold, aggregation="mean", normalize=True):
    """distances: query-to-each-reference distances (one signature)."""
    agg = aggregate(distances, aggregation)
    score = agg / max(spread, 1e-9) if normalize else agg
    ok = score <= threshold
    return Decision(list(map(float, distances)), int(np.argmin(distances)), float(score), float(threshold), bool(ok),
                    "Likely Genuine Match" if ok else "Possible Mismatch")
