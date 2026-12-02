"""Module D - feature extraction.

Four separate feature blocks are produced from one processed signature:
  shape   : contour/Hu moments/aspect ratio/area ...
  hog     : Histogram of Oriented Gradients
  texture : LBP histograms + GLCM statistics
  stroke  : skeleton length, endpoints, junctions, density ...
Each block is an independent 1-D vector, so verification (or a future SVM/KNN)
can mix them freely.
"""
import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern, graycomatrix, graycoprops

from . import config
from .skeletonization import skeleton_stats

BLOCKS = ["shape", "hog", "texture", "stroke"]


def shape_features(mask, meta):
    m = mask.astype(np.uint8)
    h, w = m.shape
    contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    areas = [cv2.contourArea(c) for c in contours]
    total_area = float(sum(areas))
    largest = float(max(areas)) if areas else 0.0
    mom = cv2.moments(m, binaryImage=True)
    hu = cv2.HuMoments(mom).flatten()
    hu_log = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)          # log scale, otherwise values are tiny
    ys, xs = np.where(mask)
    bw, bh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    extent = float(mask.sum()) / float(bw * bh)
    pts = np.column_stack([xs, ys]).astype(np.int32)
    hull_area = cv2.contourArea(cv2.convexHull(pts)) if len(pts) >= 3 else 1.0
    solidity = float(mask.sum()) / max(hull_area, 1.0)
    return np.array([*hu_log, meta["aspect_ratio"], total_area / (h * w), len(contours),
                     largest / max(total_area, 1.0), extent, solidity], dtype=np.float64)


def hog_features(gray):
    ink = 255 - gray                                               # ink = high values
    return hog(ink, orientations=config.HOG_ORIENTATIONS, pixels_per_cell=config.HOG_PIXELS_PER_CELL,
               cells_per_block=config.HOG_CELLS_PER_BLOCK, block_norm="L2-Hys",
               feature_vector=True).astype(np.float64)


def texture_features(gray, mask):
    P, R = config.LBP_POINTS, config.LBP_RADIUS
    n_bins = P + 2
    lbp = local_binary_pattern(gray, P, R, method="uniform")
    region = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # only pixels near ink
    total = max(1, int(region.sum()))
    g_hist = np.bincount(lbp[region].astype(int), minlength=n_bins) / total
    rows, cols = 2, 4
    h, w = gray.shape
    cells = []
    for r in range(rows):
        for c in range(cols):
            sl = (slice(r * h // rows, (r + 1) * h // rows), slice(c * w // cols, (c + 1) * w // cols))
            cells.append(np.bincount(lbp[sl][region[sl]].astype(int), minlength=n_bins) / total)
    q = (gray // (256 // config.GLCM_LEVELS)).astype(np.uint8)
    q = np.clip(q, 0, config.GLCM_LEVELS - 1)
    glcm = graycomatrix(q, distances=[1, 2], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
                        levels=config.GLCM_LEVELS, symmetric=True, normed=True)
    props = []
    for p in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        props.extend(np.nan_to_num(graycoprops(glcm, p).mean(axis=1)))   # mean over 4 angles, per distance
    return np.concatenate([g_hist, np.concatenate(cells), props]).astype(np.float64)


def stroke_features(mask, skel):
    h, w = mask.shape
    st = skeleton_stats(skel)
    length = max(st["length"], 1)
    density = float(mask.sum()) / (h * w)
    mean_width = float(mask.sum()) / length
    gr, gc = config.STROKE_GRID
    grid = []
    for r in range(gr):
        for c in range(gc):
            cell = skel[r * h // gr:(r + 1) * h // gr, c * w // gc:(c + 1) * w // gc]
            grid.append(cell.sum() / length)
    return np.array([length / np.hypot(h, w), st["endpoints"], st["junctions"], density, mean_width, *grid],
                    dtype=np.float64)


def extract_all(steps):
    """steps = output of enhancement.process_signature -> dict of four feature vectors."""
    mask, gray, skel, meta = steps["normalized_mask"], steps["normalized_gray"], steps["skeleton"], steps["meta"]
    return {"shape": shape_features(mask, meta), "hog": hog_features(gray),
            "texture": texture_features(gray, mask), "stroke": stroke_features(mask, skel)}
