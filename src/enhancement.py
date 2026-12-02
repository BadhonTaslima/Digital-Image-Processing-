"""Module B - signature enhancement pipeline + Module C stroke-preservation analysis."""
import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim
from scipy import ndimage as ndi

from . import config, preprocessing as pp
from .normalization import normalize_signature
from .skeletonization import skeleton, skeleton_stats


def remove_small_components(mask, min_area=None):
    min_area = config.MIN_COMPONENT_AREA if min_area is None else min_area
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= min_area
    return keep[lab]


def stroke_preserving_cleanup(mask):
    """Tiny opening removes isolated specks; tiny closing bridges 1-2 pixel gaps in strokes;
    then connected components smaller than MIN_COMPONENT_AREA are deleted.
    Kernels are deliberately small so thin pen strokes are not erased."""
    m = mask.astype(np.uint8)
    ko = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.MORPH_OPEN_KERNEL,) * 2)
    kc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (config.MORPH_CLOSE_KERNEL,) * 2)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, kc)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, ko)
    return remove_small_components(m > 0)


def process_signature(gray, enhance=True, method="otsu", use_gaussian=False):
    """Run the full pipeline and return every intermediate step (the website shows them).

    enhance=False -> 'original' baseline: only resize + threshold (no denoise/background/morphology).
    """
    steps = {"grayscale": gray}
    work = pp.resize_to_work_size(gray)
    steps["resized"] = work
    steps["noise"] = pp.noise_report(work)
    if enhance:
        den = pp.median_denoise(work)
        if use_gaussian:
            den = pp.gaussian_denoise(den)
        steps["denoised"] = den
        bgr = pp.remove_background(den)
        steps["background_removed"] = bgr
        con = pp.enhance_contrast(bgr)
        steps["contrast"] = con
        raw_mask = pp.threshold(con, method)
        steps["thresholded"] = raw_mask
        clean = stroke_preserving_cleanup(raw_mask)
        steps["cleaned"] = clean
        clean_gray = bgr
    else:
        raw_mask = pp.threshold(work, method)
        steps["thresholded"] = raw_mask
        clean = raw_mask
        steps["cleaned"] = clean
        clean_gray = work
    norm = normalize_signature(clean, clean_gray)
    steps["normalized_mask"] = norm["mask"]
    steps["normalized_gray"] = norm["gray"]
    steps["skeleton"] = skeleton(norm["mask"])
    steps["meta"] = {"aspect_ratio": norm["aspect_ratio"], "bbox": norm["bbox"],
                     "ink_area_orig": norm["ink_area_orig"]}
    return steps


def process_from_config(gray, pipeline=None):
    enhance, method = config.PIPELINES[pipeline or config.DEFAULT_PIPELINE]
    return process_signature(gray, enhance=enhance, method=method)


# ---------------- Module C: stroke preservation analysis ----------------

def stroke_preservation(gray, method="otsu"):
    """Compare the 'original' ink mask with the 'enhanced' ink mask on the same pixel grid."""
    work = pp.resize_to_work_size(gray)
    orig = pp.otsu_mask(work)   # the "original" baseline is always plain Otsu
    enh_steps = process_signature(gray, enhance=True, method=method)
    enh = enh_steps["cleaned"]
    union = orig | enh
    bbox = pp.bounding_box(union)
    if bbox is None:
        raise ValueError("No ink found for comparison.")
    o, e = pp.crop_to_bbox(orig, bbox), pp.crop_to_bbox(enh, bbox)
    so, se = skeleton(o), skeleton(e)
    tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))   # 2-pixel tolerance
    so_d = cv2.dilate(so.astype(np.uint8), tol) > 0
    se_d = cv2.dilate(se.astype(np.uint8), tol) > 0
    overlap_o = (so & se_d).sum() / max(1, so.sum()) * 100       # original skeleton kept by enhanced
    overlap_e = (se & so_d).sum() / max(1, se.sum()) * 100       # enhanced skeleton supported by original
    ssim_val = ssim((~o).astype(np.float32), (~e).astype(np.float32), data_range=1.0)
    st_o, st_e = skeleton_stats(so), skeleton_stats(se)
    return {
        "table": {
            "SSIM (original vs enhanced mask)": round(float(ssim_val), 4),
            "Skeleton overlap: original kept in enhanced (%)": round(float(overlap_o), 2),
            "Skeleton overlap: enhanced supported by original (%)": round(float(overlap_e), 2),
            "Stroke length - original": st_o["length"], "Stroke length - enhanced": st_e["length"],
            "Endpoints - original": st_o["endpoints"], "Endpoints - enhanced": st_e["endpoints"],
            "Junctions - original": st_o["junctions"], "Junctions - enhanced": st_e["junctions"],
        },
        "orig_mask": o, "enh_mask": e, "orig_skel": so, "enh_skel": se,
    }
