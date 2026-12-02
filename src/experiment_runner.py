"""Shared experiment code used by experiments/*.py (and by the website for calibration)."""
import json

import joblib
import numpy as np
import pandas as pd

from . import config, evaluation as ev, similarity as sim
from .data_loader import build_index
from .feature_extraction import BLOCKS
from .feature_store import build_feature_store
from .protocol import build_protocol
from .verification import BlockScaler, trial_scores


def prepare(pipeline, use_cache=True):
    """Index the dataset, compute/load features, and build the leak-free protocol."""
    df, skipped = build_index()
    store = build_feature_store(df, pipeline, use_cache=use_cache)
    proto = build_protocol(store.df)
    return store, proto, skipped


def fit_scaler(store, trials):
    """Scaler is fitted on VALIDATION signers' references only."""
    idx = sorted({i for t in trials for i in t.ref_idx})
    return BlockScaler().fit({b: store.blocks[b][idx] for b in BLOCKS})


def _soft(store, idx):
    return np.stack([sim.prepare_for_ssim(store.masks[i]) for i in idx])


def collect_scores(store, trials, names, metric, scaler, aggregation="mean", normalize=True):
    """Returns (genuine_scores, forged_scores) - distances (small = similar)."""
    g_all, f_all = [], []
    for t in trials:
        q_idx = t.genuine_idx + t.forged_idx
        if metric == "ssim":
            R, Q = _soft(store, t.ref_idx), _soft(store, q_idx)
        else:
            R = scaler.transform(store.block_matrix(names, t.ref_idx), names)
            Q = scaler.transform(store.block_matrix(names, q_idx), names)
        s, _ = trial_scores(R, Q, metric, aggregation, normalize)
        g_all.extend(s[:len(t.genuine_idx)])
        f_all.extend(s[len(t.genuine_idx):])
    return np.array(g_all), np.array(f_all)


def evaluate_config(store, proto, names, metric, scaler=None, aggregation="mean"):
    """Threshold from validation signers -> metrics on test signers."""
    scaler = scaler or fit_scaler(store, proto.validation)
    vg, vf = collect_scores(store, proto.validation, names, metric, scaler, aggregation)
    thr = ev.select_eer_threshold(vg, vf)
    tg, tf = collect_scores(store, proto.test, names, metric, scaler, aggregation)
    return {"threshold": thr, "val": ev.compute_metrics(vg, vf, thr), "test": ev.compute_metrics(tg, tf, thr),
            "test_scores": (tg, tf), "val_scores": (vg, vf)}


def metrics_row(label, extra, res):
    t = res["test"]
    return {**extra, "Setting": label, "Val threshold": round(res["threshold"], 4),
            "Val EER (%)": round(res["val"]["EER"] * 100, 2),
            "Test Accuracy (%)": round(t["accuracy"] * 100, 2), "Test FAR (%)": round(t["FAR"] * 100, 2),
            "Test FRR (%)": round(t["FRR"] * 100, 2), "Test EER (%)": round(t["EER"] * 100, 2),
            "Test AUC": round(t["AUC"], 4)}


def save_table(df, name):
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.TABLES_DIR / name
    df.to_csv(path, index=False)
    print("saved", path)


def save_protocol_report(proto, pipeline):
    d = proto.describe()
    d["pipeline"] = pipeline
    d["seed"] = config.RANDOM_SEED
    d["n_references_per_signer"] = config.N_REFERENCES
    config.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (config.TABLES_DIR / "protocol_report.json").write_text(json.dumps(d, indent=2))


def save_calibration(store, proto, pipeline, names, metric="euclidean"):
    """Deployed model for the website: scaler + validation threshold (never touches test signers)."""
    scaler = fit_scaler(store, proto.validation)
    vg, vf = collect_scores(store, proto.validation, names, metric, scaler)
    thr = ev.select_eer_threshold(vg, vf)
    joblib.dump({"scaler": scaler, "threshold": thr, "pipeline": pipeline, "names": names, "metric": metric,
                 "val_metrics": ev.compute_metrics(vg, vf, thr)}, config.CACHE_DIR / "calibration.joblib")
    print(f"saved calibration (threshold={thr:.4f}, {metric}, features={names})")
