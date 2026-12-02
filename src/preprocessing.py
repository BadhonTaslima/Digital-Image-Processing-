"""Module A - basic preprocessing building blocks.

Convention: grayscale images are uint8 (0 black ... 255 white).
Ink masks are bool arrays where True = signature ink.
"""
import cv2
import numpy as np

from . import config


def resize_to_work_size(gray, max_side=None):
    """Shrink very large images (never enlarge) so max(h, w) <= max_side."""
    max_side = max_side or config.WORK_MAX_SIDE
    h, w = gray.shape[:2]
    scale = max_side / max(h, w)
    if scale >= 1.0:
        return gray.copy()
    return cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)


def estimate_noise_sigma(gray):
    """Immerkaer (1996) fast noise-level estimate. Larger value = noisier image."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def noise_report(gray):
    sigma = estimate_noise_sigma(gray)
    if sigma < 2:
        level = "very low"
    elif sigma < 5:
        level = "low"
    elif sigma < 10:
        level = "moderate"
    else:
        level = "high"
    return {"sigma": sigma, "level": level}


def median_denoise(gray, k=None):
    k = k or config.MEDIAN_KERNEL
    return cv2.medianBlur(gray, k if k % 2 == 1 else k + 1)


def gaussian_denoise(gray, sigma=None):
    return cv2.GaussianBlur(gray, (0, 0), sigma or config.GAUSSIAN_SIGMA)


def enhance_contrast(gray):
    clahe = cv2.createCLAHE(clipLimit=config.CLAHE_CLIP, tileGridSize=config.CLAHE_TILE)
    return clahe.apply(gray)


def remove_background(gray, kernel=None):
    """Estimate the paper background with a large morphological closing
    (closing removes dark thin strokes), then divide the image by it.
    Result: uneven lighting / shadows / paper tint become flat white."""
    kernel = kernel or config.BG_KERNEL
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, se)
    bg = np.maximum(bg, 1)
    out = np.clip(gray.astype(np.float32) / bg.astype(np.float32) * 255.0, 0, 255)
    return out.astype(np.uint8)


def otsu_mask(gray):
    """Global Otsu threshold. Returns bool mask (True = ink)."""
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return bw > 0


def adaptive_mask(gray, block=None, c=None):
    """Local (Gaussian-weighted) adaptive threshold. Returns bool mask (True = ink)."""
    block = block or config.ADAPTIVE_BLOCK
    block = block if block % 2 == 1 else block + 1
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV,
                               block, c if c is not None else config.ADAPTIVE_C)
    return bw > 0


def threshold(gray, method):
    if method == "otsu":
        return otsu_mask(gray)
    if method == "adaptive":
        return adaptive_mask(gray)
    raise ValueError(f"Unknown threshold method: {method}")


def bounding_box(mask):
    """(x0, y0, x1, y1) of the ink (x1/y1 exclusive) or None if no ink."""
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_bbox(img, bbox, pad=0):
    x0, y0, x1, y1 = bbox
    h, w = img.shape[:2]
    return img[max(0, y0 - pad):min(h, y1 + pad), max(0, x0 - pad):min(w, x1 + pad)]
