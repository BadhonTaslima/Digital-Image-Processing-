"""Skeletonization and skeleton statistics (stroke length, endpoints, junctions)."""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

_K = np.ones((3, 3), np.uint8)


def skeleton(mask):
    """1-pixel-wide centre line of the strokes (bool array)."""
    return skeletonize(mask.astype(bool))


def _neighbour_count(skel):
    return cv2.filter2D(skel.astype(np.uint8), -1, _K, borderType=cv2.BORDER_CONSTANT) - skel.astype(np.uint8)


def skeleton_stats(skel):
    """stroke_length = number of skeleton pixels (diagonal pixels are not weighted).
    endpoint = skeleton pixel with exactly 1 neighbour.
    junction = skeleton pixel with >= 3 neighbours (touching junction pixels are merged into one)."""
    skel = skel.astype(bool)
    n = _neighbour_count(skel)
    endpoints = skel & (n == 1)
    junction_px = skel & (n >= 3)
    _, n_junctions = ndi.label(junction_px, structure=np.ones((3, 3)))
    return {"length": int(skel.sum()), "endpoints": int(endpoints.sum()), "junctions": int(n_junctions)}


def endpoint_junction_maps(skel):
    skel = skel.astype(bool)
    n = _neighbour_count(skel)
    return skel & (n == 1), skel & (n >= 3)
