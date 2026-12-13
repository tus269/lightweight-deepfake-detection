"""Post hoc (2026-12-13 positioning review): (1) seed-paired label smoothing vs logit-only KD on 3-OOD
from the stored S2 scores; (2) per-cohort KD - E0 interval, equivalence reading at +-1.5 and minimum
detectable effect, from the locked held-out results of S1. Writes review_nogpu.json."""
import json, os, pathlib
import numpy as np, pandas as pd
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = pathlib.Path(os.environ.get("DRIVE_CACHE", "drive_cache"))
SEEDS = (123, 456, 789, 2026)


def auc(y, s):
    r = stats.rankdata(s); n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    return 100.0 * (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def ci90(x):
    x = np.asarray(x, float); n = len(x); se = x.std(ddof=1) / np.sqrt(n); h = stats.t.ppf(0.95, n - 1) * se
    mde = (stats.t.ppf(0.95, n - 1) + stats.t.ppf(0.80, n - 1)) * x.std(ddof=1) / np.sqrt(n)
    lo, hi = x.mean() - h, x.mean() + h
    read = "beneficial" if lo > 1.5 else "harmful" if hi < -1.5 else "equivalent" if (lo > -1.5 and hi < 1.5) else "inconclusive"
    return {"mean": float(x.mean()), "ci90": [float(lo), float(hi)], "sd": float(x.std(ddof=1)), "mde80": float(mde),
            "reading_pm1.5": read, "per_seed": [float(v) for v in x]}


def ls_vs_logit():
    cols = [f"{a}#s{s}@best" for a in ("LS", "KD-logit", "E0") for s in SEEDS]
    per = {c: [] for c in cols}
    for ds in ("CelebDFv2", "DFDC", "DFDCP"):
        df = pd.read_csv(CACHE / "a7_eval" / f"{ds}.csv.gz", usecols=["video", "label"] + cols)
        v = df.groupby(["video", "label"], as_index=False)[cols].mean(); y = v["label"].to_numpy()
        for c in cols:
            per[c].append(auc(y, v[c].to_numpy()))
    m = {c: float(np.mean(per[c])) for c in cols}
    d = [m[f"KD-logit#s{s}@best"] - m[f"LS#s{s}@best"] for s in SEEDS]
    return {"logit_minus_LS": ci90(d),
            "LS_minus_E0": ci90([m[f"LS#s{s}@best"] - m[f"E0#s{s}@best"] for s in SEEDS]),
            "logit_minus_E0": ci90([m[f"KD-logit#s{s}@best"] - m[f"E0#s{s}@best"] for s in SEEDS])}


def cohorts():
    h = json.loads((ROOT / "work/BAKD_eval/paper_results/heldout_results.json").read_text(encoding="utf-8"))["results"]
    out = {}
    for k, r in h.items():
        try:
            d = [100 * (r[f"KD#s{s}@best"] - r[f"E0#s{s}@best"]) for s in SEEDS]
        except KeyError:
            continue
        out[k] = ci90(d)
    return out


res = {"ls_vs_logit_3ood_S2": ls_vs_logit(), "cohort_kd_minus_e0_S1": cohorts()}
(HERE / "review_nogpu.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
print(json.dumps(res, indent=1))
