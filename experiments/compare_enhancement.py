"""Experiment 3: original vs enhanced, Otsu vs adaptive (+ stroke-preservation summary).

Run:  python -m experiments.compare_enhancement
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config
from src.data_loader import build_index, load_gray, to_gray
from src.enhancement import stroke_preservation
from src.experiment_runner import evaluate_config, metrics_row, prepare, save_table
from src.verification import FEATURE_SETS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--preservation-samples", type=int, default=40)
    a = ap.parse_args()

    rows, best = [], None
    for pipeline in config.PIPELINES:
        store, proto, _ = prepare(pipeline, use_cache=not a.no_cache)
        for name, metric in [("Combined (all)", "euclidean"), ("Combined (all)", "cosine"), ("SSIM on signature image", "ssim")]:
            res = evaluate_config(store, proto, FEATURE_SETS.get(name, []), metric)
            rows.append(metrics_row(name, {"Pipeline": pipeline, "Distance": metric}, res))
            print(f"{pipeline:18s} {name:24s} {metric:9s} val EER={res['val']['EER']*100:5.2f}%  test EER={res['test']['EER']*100:5.2f}%")
            if name == "Combined (all)" and metric == "euclidean":
                v = res["val"]["EER"]                      # choose by VALIDATION only
                if best is None or v < best[0]:
                    best = (v, pipeline)
    table = pd.DataFrame(rows)
    save_table(table, "enhancement_comparison.csv")
    (config.TABLES_DIR / "best_pipeline.json").write_text(json.dumps({"pipeline": best[1], "selected_by": "lowest validation EER, Combined + Euclidean"}))
    print("Best pipeline by validation EER:", best[1])

    sub = table[(table["Setting"] == "Combined (all)") & (table["Distance"] == "euclidean")]
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(6, 4))
    plt.bar(sub["Pipeline"], sub["Test EER (%)"], color=["#9aa5d6", "#2d3a8c", "#7c4dff"][:len(sub)])
    plt.ylabel("Test EER (%) - lower is better"); plt.title("Original vs enhanced vs adaptive")
    plt.tight_layout(); plt.savefig(config.FIGURES_DIR / "enhancement_comparison.png", dpi=150); plt.close()

    # Module C summary on a random sample of genuine images
    df, _ = build_index()
    g = df[df["label"] == "genuine"]
    pick = g.sample(min(a.preservation_samples, len(g)), random_state=config.RANDOM_SEED)
    recs = []
    for p in pick["path"]:
        try:
            recs.append(stroke_preservation(to_gray(load_gray(p)), "otsu")["table"])
        except Exception as e:
            print("skip", p, e)
    if recs:
        summ = pd.DataFrame(recs).mean().round(3).rename("mean").reset_index().rename(columns={"index": "Measure"})
        save_table(summ, "stroke_preservation_summary.csv")
    print("Done.")


if __name__ == "__main__":
    main()
