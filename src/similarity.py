"""Distance / similarity functions (kept separate from the decision logic)."""
import cv2
import numpy as np
from scipy.spatial.distance import cdist
from skimage.metrics import structural_similarity as ssim

METRICS = ["euclidean", "cosine", "ssim"]


def euclidean_distance(a, b):
    return float(np.linalg.norm(a - b))


def cosine_distance(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 1.0
    return float(1.0 - np.dot(a, b) / (na * nb))


def vector_distance_matrix(A, B, metric):
    """Distances between every row of A and every row of B."""
    if metric == "euclidean":
        return cdist(A, B, "euclidean")
    if metric == "cosine":
        return np.nan_to_num(cdist(A, B, "cosine"), nan=1.0)
    raise ValueError(metric)


def prepare_for_ssim(mask, sigma=2.0):
    """Thin strokes barely overlap, so SSIM on raw masks is almost always ~0.
    A small Gaussian blur turns the mask into a soft ink-density map."""
    return cv2.GaussianBlur(mask.astype(np.float32), (0, 0), sigma)


def ssim_similarity(a_soft, b_soft):
    return float(ssim(a_soft, b_soft, data_range=1.0))


def ssim_distance(a_soft, b_soft):
    return 1.0 - ssim_similarity(a_soft, b_soft)


def ssim_distance_matrix(A_soft, B_soft):
    return np.array([[ssim_distance(a, b) for b in B_soft] for a in A_soft])
