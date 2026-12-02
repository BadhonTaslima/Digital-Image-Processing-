"""Experiment 1 & 2: feature-set comparison and distance-metric comparison.

Run:  python -m experiments.compare_features [--pipeline enhanced_otsu]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src import config, evaluation as ev
from src.experiment_runner import (evaluate_config, fit_scaler, metrics_row, prepare, save_calibration,
                                   save_protocol_report, save_table)
from src.verification import FEATURE_SETS


def default_pipeline():
    p = config.TABLES_DIR / "best_pipeline.json"
    if p.exists():
        return json.loads(p.read_text())["pipeline"]
    return config.DEFAULT_PIPELINE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pipeline", default=None, choices=list(config.PIPELINES))
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()
    pipeline = a.pipeline or default_pipeline()
    print(f"Pipeline: {pipeline}")
    store, proto, skipped = prepare(pipeline, use_cache=not a.no_cache)
    save_protocol_report(proto, pipeline)
    print(json.dumps(proto.describe(), indent=2))
    scaler = fit_scaler(store, proto.validation)

    rows, results = [], {}
    for name, blocks in FEATURE_SETS.items():
        for metric in ["euclidean", "cosine"]:
            res = evaluate_config(store, proto, blocks, metric, scaler)
            results[(name, metric)] = res
            rows.append(metrics_row(name, {"Distance": metric}, res))
            print(f"{name:16s} {metric:10s} EER(test)={res['test']['EER']*100:5.2f}%  Acc={res['test']['accuracy']*100:5.2f}%")
    res = evaluate_config(store, proto, [], "ssim")
    results[("SSIM (image)", "ssim")] = res
    rows.append(metrics_row("SSIM on signature image", {"Distance": "ssim"}, res))
    print(f"{'SSIM image':16s} {'ssim':10s} EER(test)={res['test']['EER']*100:5.2f}%")

    table = pd.DataFrame(rows)
    save_table(table, "feature_comparison.csv")
    comb = table[table["Setting"].isin(["Combined (all)", "SSIM on signature image"])]
    save_table(comb[["Setting", "Distance", "Test Accuracy (%)", "Test FAR (%)", "Test FRR (%)", "Test EER (%)", "Test AUC"]],
               "distance_comparison.csv")

    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    # bar chart: test EER per feature set
    piv = table[table["Distance"] != "ssim"].pivot(index="Setting", columns="Distance", values="Test EER (%)").loc[list(FEATURE_SETS)]
    ax = piv.plot(kind="bar", figsize=(9, 4.5), color=["#2d3a8c", "#7c4dff"])
    ax.axhline(res["test"]["EER"] * 100, color="gray", ls="--", lw=1, label="SSIM image baseline")
    ax.set_ylabel("Test EER (%)  - lower is better"); ax.set_title(f"Feature comparison ({pipeline})")
    ax.legend(); plt.xticks(rotation=30, ha="right"); plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "feature_comparison_eer.png", dpi=150); plt.close()

    # ROC: feature sets (euclidean)
    plt.figure(figsize=(6, 5))
    for name in FEATURE_SETS:
        r = results[(name, "euclidean")]
        far, tpr = ev.roc_points(*r["test_scores"])
        plt.plot(far, 1 - tpr, label=f"{name} (AUC={r['test']['AUC']:.3f})", lw=2 if name.startswith("Combined") else 1)
    plt.plot([0, 1], [1, 0], "k:", lw=0.8)
    plt.xlabel("FAR"); plt.ylabel("FRR"); plt.title("FAR-FRR curves (test signers, Euclidean)"); plt.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "roc_feature_sets.png", dpi=150); plt.close()

    # ROC: distances (combined features)
    plt.figure(figsize=(5.5, 5))
    for label, key in [("Euclidean", ("Combined (all)", "euclidean")), ("Cosine", ("Combined (all)", "cosine")),
                       ("SSIM", ("SSIM (image)", "ssim"))]:
        r = results[key]
        far, tpr = ev.roc_points(*r["test_scores"])
        plt.plot(far, tpr, label=f"{label} (AUC={r['test']['AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k:", lw=0.8)
    plt.xlabel("FAR (false positive rate)"); plt.ylabel("1 - FRR (true positive rate)")
    plt.title("ROC: distance comparison (test signers)"); plt.legend(); plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "roc_distance_comparison.png", dpi=150); plt.close()

    # score histogram of the combined/euclidean experiment
    r = results[("Combined (all)", "euclidean")]
    plt.figure(figsize=(6, 4))
    plt.hist(r["test_scores"][0], bins=30, alpha=.6, label="genuine", color="#2d3a8c")
    plt.hist(r["test_scores"][1], bins=30, alpha=.6, label="forged", color="#c0392b")
    plt.axvline(r["threshold"], color="k", ls="--", label="threshold (from validation)")
    plt.xlabel("score = distance / reference spread"); plt.ylabel("count"); plt.title("Score distribution (test signers)")
    plt.legend(); plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "score_distribution.png", dpi=150); plt.close()

    save_calibration(store, proto, pipeline, FEATURE_SETS["Combined (all)"], "euclidean")
    print("Done. Open the Streamlit website to see the results.")


if __name__ == "__main__":
    main()
