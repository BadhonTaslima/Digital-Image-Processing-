"""Central configuration for SignGuard.

Every tunable number lives here so you can explain and change it in one place.
"""
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# You can point to another dataset folder with an environment variable
# (used only for testing). Default = SignGuard/data/raw
DATA_DIR = Path(os.environ.get("SIGNGUARD_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
GENUINE_DIR = DATA_DIR / "full_org"
FORGED_DIR = DATA_DIR / "full_forg"

RESULTS_DIR = PROJECT_ROOT / "results"
PROCESSED_DIR = RESULTS_DIR / "processed_images"
FIGURES_DIR = RESULTS_DIR / "figures"
TABLES_DIR = RESULTS_DIR / "tables"
CACHE_DIR = RESULTS_DIR / "cache"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# ---- filename convention -------------------------------------------------
# CEDAR examples: original_1_1.png , forgeries_1_1.png
# Pattern = <label>_<signer>_<sample>.<ext>   (label text is ignored)
FILENAME_REGEX = r"^(?P<label>[A-Za-z]+)_(?P<signer>\d+)_(?P<sample>\d+)$"

# ---- preprocessing -------------------------------------------------------
WORK_MAX_SIDE = 600          # big images are shrunk so that max(h, w) <= this
CANVAS_SIZE = (256, 128)     # (width, height) of the normalized signature canvas
CANVAS_MARGIN = 8            # empty border (pixels) inside the canvas
MEDIAN_KERNEL = 3            # median filter size (odd)
GAUSSIAN_SIGMA = 1.0
CLAHE_CLIP = 2.0
CLAHE_TILE = (8, 8)
BG_KERNEL = 31               # structuring element for background estimation
ADAPTIVE_BLOCK = 35          # adaptive threshold neighbourhood (odd)
ADAPTIVE_C = 10
MORPH_OPEN_KERNEL = 2        # tiny, so thin strokes are not destroyed
MORPH_CLOSE_KERNEL = 3
MIN_COMPONENT_AREA = 12      # connected components smaller than this are noise (pixels, at work size)

# Pipelines used in the experiments
# name -> (enhance?, threshold method)
PIPELINES = {
    "original": (False, "otsu"),
    "enhanced_otsu": (True, "otsu"),
    "enhanced_adaptive": (True, "adaptive"),
}
DEFAULT_PIPELINE = "enhanced_otsu"

# ---- features ------------------------------------------------------------
HOG_ORIENTATIONS = 9
HOG_PIXELS_PER_CELL = (16, 16)
HOG_CELLS_PER_BLOCK = (2, 2)
LBP_POINTS = 8
LBP_RADIUS = 1
GLCM_LEVELS = 16
STROKE_GRID = (4, 8)         # rows, cols for skeleton density grid

# ---- evaluation protocol -------------------------------------------------
RANDOM_SEED = 42
N_REFERENCES = 5             # genuine samples per signer used as references
VALIDATION_SIGNER_FRACTION = 0.3   # signers used ONLY to choose thresholds
