"""Addendum 13 (post hoc, scoring only): target calibration, seed ensembles, video aggregation,
and minimum detectable effect. Methods are fixed in
input/ideas/lightweight-negative-analysis-addendum-13.md (SHA-256 in input/ideas/addendum-13.lock).

Usage: set DRIVE_CACHE to the folder holding a7_eval/ (as for q1_reanalysis.py), then
    python addendum13.py
Writes addendum13.json next to this script.
"""
from __future__ import annotations

import json
import os
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
CACHE = pathlib.Path(os.environ.get("DRIVE_CACHE", "drive_cache"))
SETS = ("CelebDFv2", "DFDC", "DFDCP")
S1 = (123, 456, 789, 2026)
S6 = (101, 202, 303, 404)
EPS = 1e-6


def col(arm, seed):
    return f"{arm}#s{seed}@best"


NEED = ([col(a, s) for a in ("E0", "KD", "EffB0", "EffB0-KD", "LS") for s in S1]
        + [col(a, s) for a in ("E0", "KD") for s in S6])


def auc(y, s):
    r = stats.rankdata(s)
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    return 100.0 * (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)


def load():
    frames, videos = {}, {}
    for ds in SETS:
        df = pd.read_csv(CACHE / "a7_eval" / f"{ds}.csv.gz", usecols=["video", "label"] + NEED)
        frames[ds] = df
        videos[ds] = df.groupby(["video", "label"], as_index=False)[NEED].mean()
    return frames, videos


def ci90(x):
    x = np.asarray(x, float); n = len(x); m = x.mean(); se = x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.95, n - 1) * se
    return {"mean": float(m), "ci90": [float(m - h), float(m + h)], "per_seed": [float(v) for v in x]}


# ---------------------------------------------------------------- Q1 target calibration
def q1(videos):
    rng = np.random.default_rng(13)
    R, KS = 500, (10, 20, 50, 100)
    out = {}
    for arm in ("E0", "KD", "EffB0", "EffB0-KD"):
        rows = {str(k): {"fpr": [], "tpr": [], "fpr_p05": [], "fpr_p95": []} for k in KS}
        rows["0.5"] = {"fpr": [], "tpr": []}
        rows["oracle"] = {"fpr": [], "tpr": []}
        for ds in SETS:
            vt = videos[ds]; y = vt["label"].to_numpy()
            for s in S1:
                sc = vt[col(arm, s)].to_numpy(); real = sc[y == 0]; fake = sc[y == 1]
                rows["0.5"]["fpr"].append((real >= 0.5).mean()); rows["0.5"]["tpr"].append((fake >= 0.5).mean())
                t_or = np.quantile(real, 0.95)
                rows["oracle"]["fpr"].append((real > t_or).mean()); rows["oracle"]["tpr"].append((fake > t_or).mean())
                for k in KS:
                    f_d, t_d = [], []
                    for _ in range(R):
                        idx = rng.choice(len(real), size=k, replace=False)
                        mask = np.ones(len(real), bool); mask[idx] = False
                        thr = np.quantile(real[idx], 0.95)
                        f_d.append((real[mask] > thr).mean()); t_d.append((fake > thr).mean())
                    rows[str(k)]["fpr"].append(np.mean(f_d)); rows[str(k)]["tpr"].append(np.mean(t_d))
                    rows[str(k)]["fpr_p05"].append(np.quantile(f_d, 0.05))
                    rows[str(k)]["fpr_p95"].append(np.quantile(f_d, 0.95))
        out[arm] = {k: {m: float(np.mean(v) * 100) for m, v in d.items()} for k, d in rows.items()}
    return out


# ---------------------------------------------------------------- Q2 seed ensembles
def ood3(videos, cols, ens=False):
    vals = []
    for ds in SETS:
        vt = videos[ds]; y = vt["label"].to_numpy()
        if ens:
            vals.append(auc(y, vt[list(cols)].mean(axis=1).to_numpy()))
        else:
            vals.append(np.mean([auc(y, vt[c].to_numpy()) for c in cols]))
    return float(np.mean(vals))


def q2(videos):
    out = {}
    for sess, seeds, arms in (("S1", S1, ("E0", "KD", "EffB0", "LS")), ("S6", S6, ("E0", "KD"))):
        d = {}
        for a in arms:
            cols = [col(a, s) for s in seeds]
            single, ens = ood3(videos, cols), ood3(videos, cols, ens=True)
            d[a] = {"single_mean": single, "ensemble": ens, "ensemble_gain": ens - single}
        d["KD_single_minus_E0_ensemble"] = d["KD"]["single_mean"] - d["E0"]["ensemble"]
        d["KD_ensemble_minus_E0_ensemble"] = d["KD"]["ensemble"] - d["E0"]["ensemble"]
        d["KD_single_minus_E0_single"] = d["KD"]["single_mean"] - d["E0"]["single_mean"]
        out[sess] = d
    return out


# ---------------------------------------------------------------- Q3 aggregation rules
def agg(series, rule):
    p = series.clip(EPS, 1 - EPS)
    if rule == "mean":
        return p.mean()
    if rule == "median":
        return p.median()
    if rule == "mean_logit":
        return np.log(p / (1 - p)).mean()
    if rule == "top_quarter":
        v = np.sort(p.to_numpy())[::-1]; return v[: max(1, len(v) // 4)].mean()
    if rule == "max":
        return p.max()
    raise ValueError(rule)


def q3(frames):
    rules = ("mean", "median", "mean_logit", "top_quarter", "max")
    out = {}
    for sess, seeds in (("S1", S1), ("S6", S6)):
        cols = [col(a, s) for a in ("E0", "KD") for s in seeds]
        res = {}
        for rule in rules:
            per = {c: [] for c in cols}
            for ds in SETS:
                g = frames[ds].groupby(["video", "label"])[cols]
                vt = g.agg(lambda x, r=rule: agg(x, r)).reset_index()
                y = vt["label"].to_numpy()
                for c in cols:
                    per[c].append(auc(y, vt[c].to_numpy()))
            diffs = [np.mean(per[col("KD", s)]) - np.mean(per[col("E0", s)]) for s in seeds]
            res[rule] = {**ci90(diffs), "E0_3ood": float(np.mean([np.mean(per[col("E0", s)]) for s in seeds])),
                         "KD_3ood": float(np.mean([np.mean(per[col("KD", s)]) for s in seeds]))}
        out[sess] = res
    return out


# ---------------------------------------------------------------- Q4 minimum detectable effect
def q4(videos):
    def diffs(seeds):
        out = []
        for s in seeds:
            e = np.mean([auc(videos[ds]["label"].to_numpy(), videos[ds][col("E0", s)].to_numpy()) for ds in SETS])
            k = np.mean([auc(videos[ds]["label"].to_numpy(), videos[ds][col("KD", s)].to_numpy()) for ds in SETS])
            out.append(k - e)
        return np.array(out)

    a8 = json.loads((ROOT / "work/BAKD_addendum8/results/addendum8_results.json").read_text(encoding="utf-8"))
    s7 = np.array(a8["kd_gain_by_checkpoint_3ood"]["KD-W - E0-W @best"]["per_seed"])
    groups = {"S1": diffs(S1), "S6": diffs(S6), "S7": s7}
    ss = sum(((g - g.mean()) ** 2).sum() for g in groups.values())
    dof = sum(len(g) - 1 for g in groups.values())
    sd = float(np.sqrt(ss / dof))
    within = {}
    for n in (4, 8):
        mde = (stats.t.ppf(0.95, n - 1) + stats.t.ppf(0.80, n - 1)) * sd / np.sqrt(n)
        within[str(n)] = float(mde)
    s_int, s_eps, n = 0.73, 0.76, 4
    across = {}
    need = None
    for k in range(3, 41):
        se = np.sqrt(2 * s_int ** 2 / k + 2 * s_eps ** 2 / (k * n))
        mde = float((stats.t.ppf(0.95, k - 1) + stats.t.ppf(0.80, k - 1)) * se)
        if k in (3, 5, 8, 10):
            across[str(k)] = mde
        if need is None and mde <= 1.74:
            need = k
    return {"pooled_sd_paired": sd, "pooled_df": dof, "group_means": {k: float(v.mean()) for k, v in groups.items()},
            "within_session_mde": within, "across_session_mde_n4": across, "sessions_needed_for_1.74": need}


def main():
    frames, videos = load()
    # reproduce the paper's S1 3-OOD before anything else
    import csv
    with open(ROOT / "work/BAKD_eval/paper_results/video_auroc_per_checkpoint.csv", newline="", encoding="utf-8") as f:
        ref = {r["model"]: float(r["ood3"]) for r in csv.DictReader(f)}
    for a in ("E0", "KD"):
        for s in S1:
            got = ood3(videos, [col(a, s)])
            assert abs(got - ref[col(a, s)]) < 0.01, (a, s, got, ref[col(a, s)])
    res = {"q1_target_calibration": q1(videos), "q2_seed_ensembles": q2(videos),
           "q3_aggregation": q3(frames), "q4_mde": q4(videos)}
    (HERE / "addendum13.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()
