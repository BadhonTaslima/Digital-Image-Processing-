"""Evaluation metrics: Accuracy, FAR, FRR, EER, ROC, AUC.

Score = DISTANCE (small = similar). A signature is ACCEPTED when distance <= threshold.
  FAR = forged signatures accepted / all forged      (security error)
  FRR = genuine signatures rejected / all genuine    (usability error)
  EER = the point where FAR == FRR
"""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def far_frr(genuine_d, forged_d, thr):
    genuine_d, forged_d = np.asarray(genuine_d), np.asarray(forged_d)
    far = float(np.mean(forged_d <= thr)) if len(forged_d) else float("nan")
    frr = float(np.mean(genuine_d > thr)) if len(genuine_d) else float("nan")
    return far, frr


def select_eer_threshold(genuine_d, forged_d):
    """Pick the threshold where FAR and FRR are closest (use ONLY validation data)."""
    cands = np.unique(np.concatenate([genuine_d, forged_d]))
    best = None
    for t in cands:
        far, frr = far_frr(genuine_d, forged_d, t)
        key = (abs(far - frr), far + frr)
        if best is None or key < best[0]:
            best = (key, float(t), far, frr)
    return best[1]


def compute_metrics(genuine_d, forged_d, thr):
    genuine_d, forged_d = np.asarray(genuine_d, float), np.asarray(forged_d, float)
    far, frr = far_frr(genuine_d, forged_d, thr)
    n_g, n_f = len(genuine_d), len(forged_d)
    correct = (n_g - frr * n_g) + (n_f - far * n_f)
    y = np.r_[np.ones(n_g), np.zeros(n_f)]
    d = np.r_[genuine_d, forged_d]
    auc = float(roc_auc_score(y, -d)) if n_g and n_f else float("nan")
    eer, _ = equal_error_rate(genuine_d, forged_d)
    return {"threshold": float(thr), "accuracy": float(correct / (n_g + n_f)), "FAR": far, "FRR": frr,
            "EER": eer, "AUC": auc, "n_genuine": n_g, "n_forged": n_f}


def equal_error_rate(genuine_d, forged_d):
    """EER computed on the given data's own ROC curve (reported for the TEST set as a rank-quality number)."""
    y = np.r_[np.ones(len(genuine_d)), np.zeros(len(forged_d))]
    fpr, tpr, thr = roc_curve(y, -np.r_[genuine_d, forged_d])
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(-thr[i])


def roc_points(genuine_d, forged_d):
    y = np.r_[np.ones(len(genuine_d)), np.zeros(len(forged_d))]
    fpr, tpr, _ = roc_curve(y, -np.r_[genuine_d, forged_d])
    return fpr, tpr          # fpr = FAR, 1 - tpr = FRR
