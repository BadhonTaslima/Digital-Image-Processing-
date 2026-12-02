"""Evaluation protocol (no data leakage).

1. Signers are split into two DISJOINT groups: validation signers and test signers
   (random but fixed seed). Thresholds / scalers are fitted on validation signers only.
2. For every signer, N_REFERENCES genuine samples are chosen as references.
3. Queries = the signer's remaining genuine samples (label genuine) + all skilled forgeries
   of that signer (label forged). Reference samples are NEVER used as queries.
4. Forged images are never used as references.
"""
from dataclasses import dataclass, field

import numpy as np

from . import config


@dataclass
class Trial:
    signer: int
    ref_idx: list
    genuine_idx: list
    forged_idx: list


@dataclass
class Protocol:
    validation: list = field(default_factory=list)
    test: list = field(default_factory=list)
    notes: list = field(default_factory=list)

    def describe(self):
        def c(trials):
            return (len(trials), sum(len(t.ref_idx) for t in trials),
                    sum(len(t.genuine_idx) for t in trials), sum(len(t.forged_idx) for t in trials))
        v, t = c(self.validation), c(self.test)
        return {"validation": {"signers": v[0], "reference_images": v[1], "genuine_queries": v[2], "forged_queries": v[3]},
                "test": {"signers": t[0], "reference_images": t[1], "genuine_queries": t[2], "forged_queries": t[3]},
                "notes": self.notes}


def build_protocol(df, n_refs=None, val_fraction=None, seed=None):
    """df must have columns signer, label, sample, valid (row positions = store indices)."""
    n_refs = n_refs or config.N_REFERENCES
    val_fraction = config.VALIDATION_SIGNER_FRACTION if val_fraction is None else val_fraction
    rng = np.random.default_rng(config.RANDOM_SEED if seed is None else seed)
    d = df[df["valid"]]
    trials, notes = [], []
    for signer, g in d.groupby("signer"):
        gen = g[g["label"] == "genuine"].sort_values("sample").index.to_numpy()
        frg = g[g["label"] == "forged"].sort_values("sample").index.to_numpy()
        if len(gen) < n_refs + 1 or len(frg) < 1:
            notes.append(f"signer {signer} skipped (genuine={len(gen)}, forged={len(frg)}; need >{n_refs} genuine and >=1 forged)")
            continue
        r = np.random.default_rng((config.RANDOM_SEED, int(signer)))
        refs = sorted(r.choice(gen, size=n_refs, replace=False).tolist())
        queries = [i for i in gen.tolist() if i not in refs]
        trials.append(Trial(int(signer), refs, queries, frg.tolist()))
    if len(trials) < 2:
        raise RuntimeError("Need at least 2 usable signers to make separate validation and test groups.")
    order = rng.permutation(len(trials))
    n_val = int(np.clip(round(val_fraction * len(trials)), 1, len(trials) - 1))
    val_ids = set(order[:n_val].tolist())
    p = Protocol(notes=notes)
    for i, t in enumerate(trials):
        (p.validation if i in val_ids else p.test).append(t)
    return p
