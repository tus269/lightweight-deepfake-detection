#!/usr/bin/env python3
"""Scoring-only sensitivity checks of 2026-12-20. Post hoc, CPU only.

  R1  backbone contrasts on DFD and WildDeepfake against the S7 baseline, paired seed by seed
      (EffB0_k - E0(S7)_k), next to the Addendum 15 version that subtracts the mean S7 offset
  R2  DF26: per-generator retention of the 0.25 SD bit-rate caliper match; a joint bit-rate and
      PNG-size caliper match; the bit-rate match without the PNG-flagged generators; the eight-seed
      KD contrast split by session; SBI on eight seeds
  R3  KD - E0 on 3-OOD modelled on seed-paired differences d_ks (random session intercept), five sessions
  R4  rank correlation of 3-OOD and cohort gains within the S1 variants only

Score files come from the local Drive copy (DRIVE_CACHE) exactly as in a15_rescoring.py; DF26 scores never
leave it, only statistics. Output: review_round3.json next to this file.
"""
import json
import math
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

import a15_rescoring as A
import a14_reml as R

HERE = pathlib.Path(__file__).resolve().parent
S1, S6 = A.S1, A.S6
A11 = A.A11


def t90(x):
    x = np.asarray(x, float)
    n = len(x)
    m = float(x.mean())
    h = float(stats.t.ppf(0.95, n - 1) * x.std(ddof=1) / math.sqrt(n))
    return {"n": n, "mean": m, "lo": m - h, "hi": m + h}


# ------------------------------------------------------------------ R1
def r1():
    out = {}
    for ds in A.COHORTS:
        vt, _ = A.load_heldout(ds)
        y = vt["label"].to_numpy()
        au = lambda c: A.fast_auc(y, vt[c].to_numpy(float))  # noqa: E731
        e0 = {s: au(A.col("E0", s)) for s in S1}
        e0w = {s: au(A.col("E0-W", s)) for s in S1}
        o7 = float(np.mean([e0w[s] - e0[s] for s in S1]))
        r = {"offset_S7_mean": o7, "offset_S7_t90": t90([e0w[s] - e0[s] for s in S1])}
        for bb in ("EffB0", "MNV3"):
            raw = [au(A.col(bb, s)) - e0[s] for s in S1]
            r[bb] = {"vs_S1": t90(raw),
                     "mean_offset_subtracted": t90([d - o7 for d in raw]),
                     "paired_vs_S7": t90([au(A.col(bb, s)) - e0w[s] for s in S1])}
        out[ds] = r
    return out


# ------------------------------------------------------------------ R2
def caliper(VT, sub, cal_sd, cols):
    """Greedy one-to-one caliper match as in a15_rescoring.eval_caliper, on one or several covariates."""
    matched, keep = {}, {}
    for g, (f_idx, r_idx) in sub.items():
        Xf = VT.loc[f_idx, cols].to_numpy(float)
        Xr = VT.loc[r_idx, cols].to_numpy(float)
        sd = np.std(np.vstack([Xf, Xr]), axis=0, ddof=1)
        cal = cal_sd * sd
        cand = []
        for ii in range(len(f_idx)):
            d = np.abs(Xr - Xf[ii])
            dist = (d / sd).max(axis=1)
            order = np.argsort(dist)
            cand.append((dist[order[0]], ii, order))
        cand.sort(key=lambda t: t[0])
        used, mf, mr = set(), [], []
        for _, ii, order in cand:
            for j in order:
                if j in used:
                    continue
                if np.all(np.abs(Xr[j] - Xf[ii]) <= cal):
                    used.add(j)
                    mf.append(f_idx[ii])
                    mr.append(r_idx[j])
                break
        keep[g] = {"fakes": int(len(f_idx)), "pairs": int(len(mf))}
        if len(mf) >= 15:
            matched[g] = (np.array(mf, int), np.array(mr, int))
    return matched, keep


def smd(a, b):
    return float(abs(a.mean() - b.mean()) / math.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2))


def macro_matched(VT, matched, c, gens=None):
    vals = []
    for g, (mf, mr) in matched.items():
        if gens is not None and g not in gens:
            continue
        idx = np.concatenate([mf, mr])
        yy = np.concatenate([np.ones(len(mf)), np.zeros(len(mr))])
        vals.append(A.fast_auc(yy, VT.loc[idx, c].to_numpy(float)))
    return float(np.mean(vals))


def r2():
    VT = A.load_df26()
    sub = A11.subsets(VT)
    out = {"generators": {}}
    png_flag = []
    for g, (fi, ri) in sub.items():
        y = np.r_[np.ones(len(fi)), np.zeros(len(ri))]
        def sep(v):
            a = A.fast_auc(y, np.r_[VT.loc[fi, v].to_numpy(float), VT.loc[ri, v].to_numpy(float)]) / 100
            return max(a, 1 - a)
        out["generators"][g] = {"bitrate_sep": sep("log_br"), "png_sep": sep("log_png")}
        if sep("log_png") >= 0.75 and sep("log_br") < 0.75:
            png_flag.append(g)
    out["png_only_flagged"] = png_flag
    seeds8 = A11.SEEDS8
    ckK = [A.col("KD", s) for s in seeds8]
    ckE = [A.col("E0", s) for s in seeds8]
    specs = {"br_025": (0.25, ["log_br"]), "br_png_025": (0.25, ["log_br", "log_png"]),
             "br_png_050": (0.50, ["log_br", "log_png"])}
    for name, (cal, cols) in specs.items():
        matched, keep = caliper(VT, sub, cal, cols)
        res = {"retention": keep, "generators_kept": sorted(matched),
               "fakes_kept": int(sum(len(m[0]) for m in matched.values())),
               "smd_after_median": {}}
        for v in ("log_br", "log_png"):
            res["smd_after_median"][v] = float(np.median([smd(VT.loc[mf, v].to_numpy(float), VT.loc[mr, v].to_numpy(float))
                                                          for mf, mr in matched.values()]))
        d = [macro_matched(VT, matched, k) - macro_matched(VT, matched, e) for k, e in zip(ckK, ckE)]
        res["KD-E0_8seeds"] = t90(d)
        if name == "br_025":
            keepg = [g for g in matched if g not in png_flag]
            d2 = [macro_matched(VT, matched, k, keepg) - macro_matched(VT, matched, e, keepg) for k, e in zip(ckK, ckE)]
            res["KD-E0_8seeds_without_png_flagged"] = t90(d2)
        out[name] = res
    pc = A11.per_checkpoint(VT, [c for c in VT.columns if A.COL.match(c)], sub)
    m = {c: v["macro"] for c, v in pc.items()}
    def con(a, b, seeds):
        return t90([m[A.col(a, s)] - m[A.col(b, s)] for s in seeds])
    out["raw"] = {"KD-E0_S1": con("KD", "E0", S1), "KD-E0_S6": con("KD", "E0", S6),
                  "KD-E0_8": con("KD", "E0", seeds8), "BAKD-E0_S1": con("BAKD", "E0", S1),
                  "BAKD-E0_S6": con("BAKD", "E0", S6), "SBI-E0_4": con("SBI", "E0", S1),
                  "SBI-E0_8": con("SBI", "E0", seeds8),
                  "SBI_8_macro": float(np.mean([m[A.col("SBI", s)] for s in seeds8]))}
    sm = [out["raw"]["KD-E0_S1"]["mean"], out["raw"]["KD-E0_S6"]["mean"]]
    out["raw"]["KD-E0_two_session_means"] = t90(sm)
    return out


# ------------------------------------------------------------------ R3
def r3():
    df = R.table(["A12", "A14B"])
    w = df.pivot_table(index=["session", "seed"], columns="arm", values="y").reset_index()
    w["d"] = w["KD"] - w["E0"]
    # balanced one-way random-effects model on d: REML estimate of beta is the grand mean,
    # its SE uses the between-session mean square (session means), df = sessions - 1
    sess = w.groupby("session")["d"].mean()
    k, n = len(sess), int(w.groupby("session").size().iloc[0])
    msb = n * sess.var(ddof=1)
    msw = float(((w["d"] - w.groupby("session")["d"].transform("mean")) ** 2).sum() / (k * (n - 1)))
    s2_sess = max((msb - msw) / n, 0.0)
    se = math.sqrt(msb / (k * n))
    b = float(w["d"].mean())
    h = float(stats.t.ppf(0.95, k - 1) * se)
    out = {"sessions": k, "seeds_per_session": n, "beta": b, "ci90": [b - h, b + h],
           "sd_session_of_d": math.sqrt(s2_sess), "sd_within_of_d": math.sqrt(msw)}
    rep = w[w["session"] != "S1"]
    sr = rep.groupby("session")["d"].mean()
    out["replications_only"] = t90(sr.to_numpy())
    return out


# ------------------------------------------------------------------ R4
def r4():
    ood = A.load_ood()
    held = {ds: A.load_heldout(ds)[0] for ds in A.COHORTS}
    arms = {"KD": S1, "BAKD": S1, "SBI": (123, 456, 789), "DEG": (123, 456, 789), "RES320": (123, 456, 789)}
    def mean_auc(tables, c):
        return float(np.mean([A.fast_auc(t["label"].to_numpy(), t[c].to_numpy(float)) for t in tables]))
    def gain(tables, arm, seeds):
        return float(np.mean([mean_auc(tables, A.col(arm, s)) - mean_auc(tables, A.col("E0", s)) for s in seeds]))
    dev = {a: gain([ood[d] for d in A.OOD], a, s) for a, s in arms.items()}
    out = {"dev_gain": dev}
    for ds in A.COHORTS:
        coh = {a: gain([held[ds]], a, s) for a, s in arms.items()}
        rho = stats.spearmanr([dev[a] for a in arms], [coh[a] for a in arms]).correlation
        out[ds] = {"gain": coh, "spearman": float(rho)}
    return out


def main():
    res = {"R1": r1(), "R2": r2(), "R3": r3(), "R4": r4()}
    (HERE / "review_round3.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1)[:12000])


if __name__ == "__main__":
    main()
