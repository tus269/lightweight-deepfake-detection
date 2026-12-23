"""Post-hoc cohort analyses (2026-12-20): scoring only, stored video scores.

1. WildDeepfake parent structure: the 806 test sequences come from 157 release archives
   (the coarsest grouping the release provides; we treat them as parent videos).
2. Registered KD - E0 on DFD and WildDeepfake in S1, S6, S7 (stored scores): seed t-interval,
   a two-level bootstrap over seeds and sequences, and a two-level bootstrap over seeds and archives
   (WildDeepfake) or videos (DFD).
3. Operating points on the cohorts: TPR at 1% and 5% FPR (oracle, set on the cohort's real videos)
   and FPR / TPR at the label-free threshold 0.5.

Inputs (copied from Drive): drive_cache/BAKD_addendum{,7,8}/heldout/{DFD,WildDF}.csv.gz
Output: cohort_review.json
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

HERE = Path(__file__).resolve().parent
DC = HERE / "drive_cache"
B = 2000
RNG = np.random.default_rng(20261220)

SESS = {  # session: (file dir, E0 columns, KD columns)
    "S1": ("BAKD_addendum", [f"E0#s{s}@best" for s in (123, 456, 789, 2026)],
           [f"KD#s{s}@best" for s in (123, 456, 789, 2026)]),
    "S6": ("BAKD_addendum7", [f"E0#s{s}@best" for s in (101, 202, 303, 404)],
           [f"KD#s{s}@best" for s in (101, 202, 303, 404)]),
    "S7": ("BAKD_addendum8", [f"E0-W#s{s}@best" for s in (123, 456, 789, 2026)],
           [f"KD-W#s{s}@best" for s in (123, 456, 789, 2026)]),
}


def load(sdir, ds, cols):
    f = pd.read_csv(DC / sdir / "heldout" / f"{ds}.csv.gz", usecols=["video", "label", *cols])
    v = f.groupby(["video", "label"], as_index=False)[cols].mean()  # video = mean frame score
    p = v["video"].str.split("/")
    v["group"] = (p.str[0] + "/" + p.str[1]) if ds == "WildDF" else v["video"]
    return v


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return [float(x.mean()), float(x.mean() - h), float(x.mean() + h)]


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr))


def boot(v, e0, kd, by):
    """Two-level bootstrap: seeds with replacement, items resampled by `by` within each label."""
    y = v["label"].to_numpy()
    groups = {lab: v.loc[v.label == lab, by].unique() for lab in (0, 1)}
    idx_of = v.groupby(by).indices
    E, K = v[e0].to_numpy(), v[kd].to_numpy()
    out = []
    for _ in range(B):
        rows = np.concatenate([np.concatenate([idx_of[g] for g in RNG.choice(groups[lab], len(groups[lab]))])
                               for lab in (0, 1)])
        ks = RNG.integers(0, len(e0), len(e0))
        yy = y[rows]
        out.append(np.mean([roc_auc_score(yy, K[rows, k]) - roc_auc_score(yy, E[rows, k]) for k in ks]) * 100)
    return [float(np.percentile(out, 5)), float(np.percentile(out, 95))]


res = {"note": "post hoc; registered KD - E0 per session on stored cohort scores; AUROC/TPR/FPR in points",
       "bootstrap_B": B}
w = load("BAKD_addendum", "WildDF", SESS["S1"][1][:1])
res["wilddf_structure"] = {
    "sequences": int(len(w)), "archives": int(w.group.nunique()),
    "archives_real": int(w[w.label == 0].group.nunique()), "archives_fake": int(w[w.label == 1].group.nunique()),
    "sequences_per_archive": {k: float(v) for k, v in w.groupby("group").size().describe()[["min", "50%", "max"]].items()},
}
for ds in ("DFD", "WildDF"):
    for sess, (sdir, e0, kd) in SESS.items():
        v = load(sdir, ds, e0 + kd)
        y = v["label"].to_numpy()
        r = {}
        r["auroc_t90"] = t90([(roc_auc_score(y, v[k]) - roc_auc_score(y, v[e])) * 100 for e, k in zip(e0, kd)])
        r["boot_items"] = boot(v.assign(item=v["video"]), e0, kd, "item")
        if ds == "WildDF":
            r["boot_archives"] = boot(v, e0, kd, "group")
        for f in (0.01, 0.05):
            r[f"tpr@{f}"] = {"E0": float(np.mean([tpr_at(y, v[e], f) for e in e0]) * 100),
                             "KD - E0": t90([(tpr_at(y, v[k], f) - tpr_at(y, v[e], f)) * 100 for e, k in zip(e0, kd)])}
        for a, cols in (("E0", e0), ("KD", kd)):
            r[f"at_0.5_{a}"] = {"fpr": float(np.mean([(v.loc[v.label == 0, c] >= 0.5).mean() for c in cols]) * 100),
                                "tpr": float(np.mean([(v.loc[v.label == 1, c] >= 0.5).mean() for c in cols]) * 100)}
        res[f"{ds}/{sess}"] = r
        print(ds, sess, {k: (np.round(v_, 2).tolist() if isinstance(v_, list) else v_) for k, v_ in r.items()})
(HERE / "cohort_review.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(res["wilddf_structure"])
