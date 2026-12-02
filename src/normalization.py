"""Centering and size normalization (Module A + 'alignment' of Module B).

Every signature becomes the same canvas size, aspect ratio preserved,
and the ink centre of mass is moved to the canvas centre.
"""
import cv2
import numpy as np

from . import config
from .preprocessing import bounding_box, crop_to_bbox


def normalize_signature(mask, gray_clean=None, canvas=None, margin=None, align_centroid=True):
    """Crop to the ink bounding box, resize (keep aspect ratio), centre on canvas.

    Returns dict(mask, gray, bbox, aspect_ratio, ink_area_orig) or raises ValueError
    when the image contains no ink.
    """
    cw, ch = canvas or config.CANVAS_SIZE
    margin = config.CANVAS_MARGIN if margin is None else margin
    bbox = bounding_box(mask)
    if bbox is None:
        raise ValueError("No signature ink found in the image (blank or threshold failed).")

    m = crop_to_bbox(mask, bbox).astype(np.uint8) * 255
    g = crop_to_bbox(gray_clean, bbox) if gray_clean is not None else np.where(m > 0, 0, 255).astype(np.uint8)
    bh, bw = m.shape
    aspect = bw / bh

    scale = min((cw - 2 * margin) / bw, (ch - 2 * margin) / bh)
    nw, nh = max(1, int(round(bw * scale))), max(1, int(round(bh * scale)))
    m_r = cv2.resize(m, (nw, nh), interpolation=cv2.INTER_AREA) > 64     # low threshold keeps thin strokes
    g_r = cv2.resize(g, (nw, nh), interpolation=cv2.INTER_AREA)

    can_m = np.zeros((ch, cw), bool)
    can_g = np.full((ch, cw), 255, np.uint8)
    x0, y0 = (cw - nw) // 2, (ch - nh) // 2
    can_m[y0:y0 + nh, x0:x0 + nw] = m_r
    can_g[y0:y0 + nh, x0:x0 + nw] = np.where(m_r, g_r, 255)

    if align_centroid:
        ys, xs = np.where(can_m)
        if len(xs):
            dx = int(round(cw / 2 - xs.mean()))
            dy = int(round(ch / 2 - ys.mean()))
            # keep the whole signature inside the canvas margins
            dx = int(np.clip(dx, margin - xs.min(), cw - margin - 1 - xs.max()))
            dy = int(np.clip(dy, margin - ys.min(), ch - margin - 1 - ys.max()))
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            can_m = cv2.warpAffine(can_m.astype(np.uint8), M, (cw, ch), flags=cv2.INTER_NEAREST) > 0
            can_g = cv2.warpAffine(can_g, M, (cw, ch), flags=cv2.INTER_NEAREST, borderValue=255)

    return {"mask": can_m, "gray": can_g, "bbox": bbox, "aspect_ratio": float(aspect),
            "ink_area_orig": int(mask.sum())}
