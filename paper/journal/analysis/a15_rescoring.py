#!/usr/bin/env python3
"""Addendum 15: five scoring-only re-analyses (exploratory, post hoc). CPU only.

Pre-specification: input/ideas/lightweight-negative-analysis-addendum-15.md (hash in input/ideas/addendum-15.lock).

  Q1  DF26 bit-rate adjustment of the backbone contrasts (nine specifications)
  Q2  per-generator teacher-student agreement on DF26 (GenD with KD - E0; FA with KDL-FA - E0-S)
  Q3  intervals that include test-video sampling (two-level bootstrap)
  Q4  backbone contrasts on DFD and WildDeepfake corrected for the S1 baseline offset
  Q5  minimum detectable effect across the uncertainty of the arm-by-session SD

Score files are read from a local copy of the project Drive (DRIVE_CACHE, as in q1_reanalysis.py):
  a7_eval/{CelebDFv2,DFDC,DFDCP}.csv.gz
  BAKD_addendum/heldout/{DFD,WildDF}.csv.gz        (S1 paper columns and S2 Addendum-1 columns)
  BAKD_addendum6/heldout/{DFD,WildDF}.csv.gz       (S5, MobileNetV3-Large +- KD)
  BAKD_addendum7/heldout/{DFD,WildDF}.csv.gz       (S6)
  BAKD_addendum8/heldout/{DFD,WildDF}.csv.gz       (S7)
  BAKD_addendum3/UADFV.csv.gz
  df26_scores/g*.csv.gz                            (DF26; licence: scores stay on the Drive, only statistics leave)

Pre-flight: every file must exist and every video AUROC recomputed from it must match the reported value within
0.01 points; an analysis whose files fail is reported as not run. The DF26 bit-rate adjustments are copied
unchanged from q1_reanalysis.py (part 3) and df26_strat_ipw.py, and the copies are checked against their
published outputs before use.

Output: a15_results.json and a15_table.md next to this file.
"""
import csv
import json
import math
import os
import pathlib
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / "work"
CACHE = pathlib.Path(os.environ.get("DRIVE_CACHE", HERE / "drive_cache"))
sys.path.insert(0, str(WORK / "BAKD_addendum11"))
import addendum11_stats as A11  # noqa: E402

SEED = 1515
B = int(os.environ.get("A15_BOOT", "2000"))
TOL = 0.01
MARGIN = A11.MARGIN
S1 = (123, 456, 789, 2026)
S6 = (101, 202, 303, 404)
OOD = ("CelebDFv2", "DFDC", "DFDCP")
COHORTS = ("DFD", "WildDF")
HELD_FILES = {"S1S2": "BAKD_addendum/heldout", "S5": "BAKD_addendum6/heldout",
              "S6": "BAKD_addendum7/heldout", "S7": "BAKD_addendum8/heldout"}
COL = re.compile(r"^(?P<arm>[^#@]+)#s(?P<seed>\d+)@best$")


def col(arm, seed):
    return f"{arm}#s{seed}@best"


def jload(rel):
    return json.loads((WORK / rel).read_text(encoding="utf-8"))


# ------------------------------------------------------------------ statistics helpers
def fast_auc(y, s):
    """AUROC in points (ties averaged), as in q1_reanalysis.py."""
    pos = y == 1
    n1, n0 = int(pos.sum()), int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = stats.rankdata(s)
    return float(100.0 * (r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def t90(x):
    x = np.asarray(x, float)
    n, m = len(x), float(x.mean())
    se = float(x.std(ddof=1) / math.sqrt(n))
    h = float(stats.t.ppf(0.95, n - 1) * se)
    return {"n": n, "mean": m, "ci90": [m - h, m + h], "excludes_zero": bool(m - h > 0 or m + h < 0),
            "reading": A11.reading(m - h, m + h), "per_seed": [float(v) for v in x]}


def pct90(draws):
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    lo, hi = float(np.percentile(d, 5)), float(np.percentile(d, 95))
    return {"ci90": [lo, hi], "excludes_zero": bool(lo > 0 or hi < 0), "reading": A11.reading(lo, hi),
            "valid_draws": int(len(d))}


def video_table(frames, cols):
    return frames.groupby(["video", "label"], as_index=False)[cols].mean()


# ------------------------------------------------------------------ loading
def ckpt_cols(df):
    return [c for c in df.columns if COL.match(c)]


def load_heldout(cohort):
    """Video table of one cohort with the columns of every session; a column present in several files is taken
    from the first and must agree with the others."""
    vt, src = None, {}
    for tag, rel in HELD_FILES.items():
        p = CACHE / rel / f"{cohort}.csv.gz"
        if not p.is_file():
            src[tag] = "missing"
            continue
        fr = pd.read_csv(p)
        cols = ckpt_cols(fr)
        v = video_table(fr, cols)
        src[tag] = "ok"
        if vt is None:
            vt = v
            continue
        m = vt.merge(v, on=["video", "label"], how="outer", suffixes=("", "__new"), indicator=True)
        assert (m["_merge"] == "both").all(), f"{p}: other videos than {HELD_FILES['S1S2']}"
        for c in cols:
            if c in vt.columns:
                assert np.allclose(m[c], m[c + "__new"], atol=1e-6), f"{p}: {c} differs from an earlier file"
        vt = m.drop(columns=[c for c in m.columns if c.endswith("__new")] + ["_merge"])
    return vt, src


def load_ood():
    out = {}
    for ds in OOD:
        p = CACHE / "a7_eval" / f"{ds}.csv.gz"
        if p.is_file():
            fr = pd.read_csv(p)
            out[ds] = video_table(fr, ckpt_cols(fr))
    return out


def load_uadfv():
    p = CACHE / "BAKD_addendum3" / "UADFV.csv.gz"
    if not p.is_file():
        return None
    fr = pd.read_csv(p)
    return video_table(fr, ckpt_cols(fr) + [c for c in ("GenD_teacher",) if c in fr.columns])


def load_df26():
    """Copied unchanged from df26_strat_ipw.py (loader), plus box side as in q1_reanalysis.py part 3."""
    lock = jload("BAKD_addendum11/results/df26_lock.json")
    vs = [v for v in lock["videos"] if not v["excluded"]]
    rows = []
    for v in vs:
        br = v["bytes"] / (v["n_frames"] / v["fps"]) if v["fps"] > 0 and v["n_frames"] > 0 else float("nan")
        png = float(np.mean(v["png_bytes"]))
        rows.append(dict(video=v["key"], label=v["label"], scenario=v["scenario"], generator=v["generator"],
                         bitrate=br, log_br=math.log1p(br), log_png=math.log1p(png)))
    meta = pd.DataFrame(rows)
    fm = pd.DataFrame([dict(member=f'{v["key"]}/{j:02d}.png', video=v["key"]) for v in vs for j in range(len(v["indices"]))])
    shards = sorted((CACHE / "df26_scores").glob("g*.csv.gz"))
    if not shards:
        return None
    parts = []
    for sp in shards:
        d = pd.read_csv(sp)
        assert list(d["member"]) == list(fm["member"]), f"member order mismatch in {sp.name}"
        parts.append(d.drop(columns=["member"]))
    FR = pd.concat([fm] + parts, axis=1)
    VT = meta.merge(FR.groupby("video", as_index=False).mean(numeric_only=True), on="video")
    assert len(VT) == len(vs)
    return VT


# ------------------------------------------------------------------ pre-flight
def preflight(held, ood, uadfv, VT):
    """Recompute reported video AUROCs; returns {source: [mismatch messages]} (empty list = passed)."""
    bad = {}

    def check(src, name, got, want):
        if not (np.isfinite(got) and abs(got - want) <= TOL):
            bad.setdefault(src, []).append(f"{name}: {got:.4f} vs reported {want:.4f}")
        else:
            bad.setdefault(src, [])

    def auc_of(vt, c):
        return fast_auc(vt["label"].to_numpy(), vt[c].to_numpy(float))

    paper = jload("BAKD_eval/paper_results/heldout_results.json")["results"]
    add = jload("BAKD_addendum/results/addendum_results.json")["heldout"]
    a6 = jload("BAKD_addendum6/results/addendum6_results.json")["heldout"]
    a7 = jload("BAKD_addendum7/results/addendum7_results.json")["heldout"]
    a8 = jload("BAKD_addendum8/results/addendum8_results.json")["heldout"]
    for ds in COHORTS:
        vt, src = held[ds]
        if vt is None or src.get("S1S2") != "ok":
            bad[f"S1S2/{ds}"] = ["file missing"]
            continue
        for arm in ("E0", "KD"):
            for s in S1:
                w = paper[ds][col(arm, s)]
                check(f"S1S2/{ds}", col(arm, s), auc_of(vt, col(arm, s)), w * 100 if w <= 1 else w)
        e0 = {s: auc_of(vt, col("E0", s)) for s in S1}
        r = add[ds]["EffB0"]
        for s, d in zip(r.get("seeds", S1), r["per_seed"]):
            check(f"S1S2/{ds}", f"EffB0-E0 s{s}", auc_of(vt, col("EffB0", s)) - e0[s], d)
        for tag, rec, arm, base in (("S5", a6[ds].get("MNV3 - E0"), "MNV3", "E0"),
                                    ("S6", a7[ds]["KD - E0"].get("new"), "KD", "E0"),
                                    ("S7", a8[ds]["KD-W - E0-W @best"], "KD-W", "E0-W")):
            if src.get(tag) != "ok" or rec is None:
                bad[f"{tag}/{ds}"] = ["file missing or nothing reported"]
                continue
            for s, d in zip(rec["seeds"], rec["per_seed"]):
                if col(arm, s) in vt and col(base, s) in vt:
                    check(f"{tag}/{ds}", f"{arm}-{base} s{s}", auc_of(vt, col(arm, s)) - auc_of(vt, col(base, s)), d)
                else:
                    bad.setdefault(f"{tag}/{ds}", []).append(f"{col(arm, s)} or {col(base, s)} absent")
        if src.get("S7") == "ok":
            check(f"S7/{ds}", "mean E0-W", float(np.mean([auc_of(vt, col("E0-W", s)) for s in S1])),
                  a8[ds]["mean_auroc"]["E0-W@best"])
    # 3-OOD: S1 against the paper table, S6 against Addendum 7
    if len(ood) == 3:
        with open(WORK / "BAKD_eval/paper_results/video_auroc_per_checkpoint.csv", newline="", encoding="utf-8") as f:
            s1csv = {r["model"]: float(r["ood3"]) for r in csv.DictReader(f)}
        o3 = lambda c: float(np.mean([auc_of(ood[d], c) for d in OOD]))  # noqa: E731
        for arm in ("E0", "KD"):
            for s in S1:
                w = s1csv[col(arm, s)]
                check("a7_eval", col(arm, s), o3(col(arm, s)), w * 100 if w <= 1 else w)
        rec = jload("BAKD_addendum7/results/addendum7_results.json")["contrasts_3ood"]["KD - E0"]["new"]
        for s, d in zip(rec.get("seeds", S6), rec["per_seed"]):
            check("a7_eval", f"KD-E0 s{s}", o3(col("KD", s)) - o3(col("E0", s)), d)
    else:
        bad["a7_eval"] = ["file missing"]
    if uadfv is not None:
        for c, w in jload("BAKD_addendum3/results/fresh_results.json")["per_checkpoint"].items():
            if c in uadfv:
                check("UADFV", c, auc_of(uadfv, c), w)
    else:
        bad["UADFV"] = ["file missing"]
    if VT is not None:
        pc = A11.per_checkpoint(VT, [c for c in VT.columns if c in jload("BAKD_addendum11/results/addendum11_results.json")["per_checkpoint"]],
                                A11.subsets(VT))
        for c, w in jload("BAKD_addendum11/results/addendum11_results.json")["per_checkpoint"].items():
            if c in pc:
                check("DF26", c, pc[c]["macro"], w["macro"] if isinstance(w, dict) else w)
    else:
        bad["DF26"] = ["file missing"]
    return bad


def passed(bad, *srcs):
    return all(s in bad and not bad[s] for s in srcs)


# ------------------------------------------------------------------ DF26 adjustments (copied unchanged)
def df26_adjusted(VT, ckpt):
    """Nine macro-AUROC specifications per checkpoint. Bodies copied from q1_reanalysis.py part 3
    (residualization, caliper matching) and df26_strat_ipw.py (stratification, IPW)."""
    sub = A11.subsets(VT)

    def eval_residualized(fit_on, use_logit):
        gen_res = {c: {} for c in ckpt}
        for g, (f_idx, r_idx) in sub.items():
            idx = np.concatenate([f_idx, r_idx])
            y_sub = VT.loc[idx, "label"].to_numpy()
            X_sub = np.column_stack([np.ones(len(idx)), VT.loc[idx, "log_br"].to_numpy(), VT.loc[idx, "log_png"].to_numpy()])
            fit_mask = (y_sub == 0) if fit_on == "reals" else np.ones(len(idx), dtype=bool)
            pinv_X = np.linalg.pinv(X_sub[fit_mask])
            for c in ckpt:
                s = VT.loc[idx, c].to_numpy(dtype=float)
                if use_logit:
                    s_c = np.clip(s, 1e-5, 1.0 - 1e-5)
                    s_t = np.log(s_c / (1.0 - s_c))
                else:
                    s_t = s
                beta = pinv_X @ s_t[fit_mask]
                gen_res[c][g] = fast_auc(y_sub, s_t - X_sub @ beta)
        return {c: float(np.mean(list(gen_res[c].values()))) for c in ckpt}

    def eval_caliper(caliper_sd):
        matched = {}
        for g, (f_idx, r_idx) in sub.items():
            br_f = VT.loc[f_idx, "log_br"].to_numpy()
            br_r = VT.loc[r_idx, "log_br"].to_numpy()
            cal = caliper_sd * float(np.std(np.concatenate([br_f, br_r]), ddof=1))
            used_r, m_f, m_r, dists = set(), [], [], []
            for ii, fi in enumerate(f_idx):
                diff = np.abs(br_r - br_f[ii])
                order_r = np.argsort(diff)
                dists.append((diff[order_r[0]], ii, fi, order_r))
            dists.sort(key=lambda x: x[0])
            for _, ii, fi, order_r in dists:
                for rj_pos in order_r:
                    rj = r_idx[rj_pos]
                    if rj not in used_r and abs(br_f[ii] - VT.loc[rj, "log_br"]) <= cal:
                        used_r.add(rj)
                        m_f.append(fi)
                        m_r.append(rj)
                        break
            if len(m_f) >= 15:
                matched[g] = (np.array(m_f, dtype=int), np.array(m_r, dtype=int))
        out = {}
        for c in ckpt:
            vals = []
            for g, (mf, mr) in matched.items():
                idx = np.concatenate([mf, mr])
                vals.append(fast_auc(np.concatenate([np.ones(len(mf)), np.zeros(len(mr))]), VT.loc[idx, c].to_numpy(dtype=float)))
            out[c] = float(np.mean(vals)) if vals else float("nan")
        return out

    strat = {c: [] for c in ckpt}
    ipw = {c: [] for c in ckpt}
    for g, (fi, ri) in sub.items():
        idx = np.concatenate([fi, ri])
        y = VT.loc[idx, "label"].to_numpy()
        lb = VT.loc[idx, "log_br"].to_numpy()
        q = pd.qcut(lb, 5, labels=False, duplicates="drop")
        ok = [k for k in np.unique(q) if (y[q == k] == 1).sum() >= 5 and (y[q == k] == 0).sum() >= 5]
        X = VT.loc[idx, ["log_br", "log_png"]].to_numpy()
        X = (X - X.mean(0)) / X.std(0)
        p = np.clip(LogisticRegression(C=1e6, max_iter=1000).fit(X, y).predict_proba(X)[:, 1], 0.05, 0.95)
        w = np.where(y == 1, 1 / p, 1 / (1 - p))
        for c in ckpt:
            s = VT.loc[idx, c].to_numpy(float)
            if ok:
                aucs = [roc_auc_score(y[q == k], s[q == k]) * 100 for k in ok]
                strat[c].append(float(np.average(aucs, weights=[(q == k).sum() for k in ok])))
            ipw[c].append(roc_auc_score(y, s, sample_weight=w) * 100)
    pc = A11.per_checkpoint(VT, ckpt, sub)
    return {
        "raw": {c: pc[c]["macro"] for c in ckpt},
        "resid_reals_prob": eval_residualized("reals", False),
        "resid_reals_logit": eval_residualized("reals", True),
        "resid_pool_prob": eval_residualized("pooled", False),
        "resid_pool_logit": eval_residualized("pooled", True),
        "caliper_025": eval_caliper(0.25),
        "caliper_050": eval_caliper(0.50),
        "stratified_q5": {c: float(np.mean(v)) for c, v in strat.items() if v},
        "ipw": {c: float(np.mean(v)) for c, v in ipw.items()},
    }


def check_reuse(spec):
    """The copies must reproduce the published DF26 adjustments of EffB0-KD - EffB0 and MNV3-KD - MNV3."""
    q1 = json.loads((HERE / "q1_reanalysis.json").read_text(encoding="utf-8"))["df26_confound_adjusted"]["contrasts"]
    si = json.loads((HERE / "df26_strat_ipw.json").read_text(encoding="utf-8"))["contrasts"]
    for lab, a, b in (("EffB0-KD - EffB0 (4s)", "EffB0-KD", "EffB0"), ("MNV3-KD - MNV3 (4s)", "MNV3-KD", "MNV3")):
        for name, m in spec.items():
            got = float(np.mean([m[col(a, s)] - m[col(b, s)] for s in S1]))
            want = (q1[lab][name] if name in q1[lab] else si[lab][name])["mean"]
            assert abs(got - want) < 1e-6, f"reuse check failed: {lab} {name} {got} vs {want}"


# ------------------------------------------------------------------ Q1
Q1_PAIRS = [("EffB0 - E0", "EffB0", "E0"), ("MNV3 - E0", "MNV3", "E0"),
            ("EffB0-KD - EffB0", "EffB0-KD", "EffB0"), ("MNV3-KD - MNV3", "MNV3-KD", "MNV3")]


def q1_reading(ests):
    means = [e["mean"] for e in ests.values()]
    signs = {np.sign(m) for m in means}
    if len(signs) > 1:
        return "sign-unstable"
    sgn = signs.pop()
    if all((e["ci90"][0] > 0) if sgn > 0 else (e["ci90"][1] < 0) for e in ests.values()):
        return "robust to bit rate"
    return "mixed"


def q1(VT):
    ckpt = sorted({col(x, s) for x in ("E0", "EffB0", "MNV3", "EffB0-KD", "MNV3-KD") for s in S1})
    spec = df26_adjusted(VT, ckpt)
    check_reuse(spec)
    out = {}
    for lab, a, b in Q1_PAIRS:
        ests = {name: t90([m[col(a, s)] - m[col(b, s)] for s in S1]) for name, m in spec.items()}
        out[lab] = {"specifications": ests, "reading": q1_reading(ests),
                    "cross_session": lab in ("EffB0 - E0", "MNV3 - E0")}
    return out


# ------------------------------------------------------------------ Q2
def logit(p):
    p = np.clip(np.asarray(p, float), 1e-5, 1 - 1e-5)
    return np.log(p / (1 - p))


def boot_spearman(x, y, rng):
    x, y = np.asarray(x), np.asarray(y)
    rho = float(stats.spearmanr(x, y)[0])
    k, draws = len(x), []
    for _ in range(B):
        i = rng.integers(0, k, k)
        r = stats.spearmanr(x[i], y[i])[0] if len(set(x[i])) > 1 and len(set(y[i])) > 1 else np.nan
        draws.append(r)
    d = np.asarray(draws, float)
    d = d[np.isfinite(d)]
    return {"rho": rho, "ci90": [float(np.percentile(d, 5)), float(np.percentile(d, 95))], "valid_draws": int(len(d))}


def q2(VT):
    sub = A11.subsets(VT)
    y = VT["label"].to_numpy()

    def one(teacher, student, base, seeds):
        T, K, A = {}, {}, {}
        for g, (f, r) in sub.items():
            idx = np.concatenate([f, r])
            yy = y[idx]
            au = lambda c: fast_auc(yy, VT[c].to_numpy(float)[idx])  # noqa: E731
            ag = lambda c: float(stats.spearmanr(logit(VT[c].to_numpy()[idx]), logit(VT[teacher].to_numpy()[idx]))[0])  # noqa: E731
            T[g] = au(teacher) - float(np.mean([au(col(base, s)) for s in seeds]))
            K[g] = float(np.mean([au(col(student, s)) - au(col(base, s)) for s in seeds]))
            A[g] = float(np.mean([ag(col(student, s)) - ag(col(base, s)) for s in seeds]))
        gs = sorted(sub)
        rng = np.random.default_rng(SEED)
        return {"generators": gs, "T_g": T, "K_g": K, "A_g": A,
                "n_A_positive": int(sum(A[g] > 0 for g in gs)),
                "K_negative_where_T_positive": [g for g in gs if K[g] < 0 and T[g] > 0],
                "spearman_K_T": boot_spearman([K[g] for g in gs], [T[g] for g in gs], rng),
                "spearman_A_T": boot_spearman([A[g] for g in gs], [T[g] for g in gs], rng),
                "note": "descriptive; the subsets share their real videos"}

    return {"GenD: KD - E0 (8 seeds)": one("GenD_teacher", "KD", "E0", A11.SEEDS8),
            "FA: KDL-FA - E0-S (S9, 4 seeds)": one("FA_teacher", "KDL-FA", "E0-S", A11.SEEDS4)}


# ------------------------------------------------------------------ Q3
def class_resample(y, rng):
    r, f = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    return np.concatenate([rng.choice(r, len(r)), rng.choice(f, len(f))])


def boot_cohort(tables, metric, contrasts, rng):
    """Two-level bootstrap. tables: list of video tables (one per test set); metric(list of resampled tables, col)
    gives the checkpoint score. contrasts: label -> (a, b, seeds). Returns label -> list of draws."""
    draws = {lab: [] for lab in contrasts}
    for _ in range(B):
        picks = {lab: rng.integers(0, len(seeds), len(seeds)) for lab, (_, _, seeds) in contrasts.items()}
        rs = [t.iloc[class_resample(t["label"].to_numpy(), rng)] for t in tables]
        cache = {}
        for lab, (a, b, seeds) in contrasts.items():
            vals = []
            for i in picks[lab]:
                s = seeds[i]
                for c in (col(a, s), col(b, s)):
                    if c not in cache:
                        cache[c] = metric(rs, c)
                vals.append(cache[col(a, s)] - cache[col(b, s)])
            draws[lab].append(float(np.mean(vals)))
    return draws


def mean_auc(tables, c):
    return float(np.mean([fast_auc(t["label"].to_numpy(), t[c].to_numpy(float)) for t in tables]))


def boot_df26(VT, contrasts, rng):
    """DF26: reals resampled once per draw and shared by all subsets; fakes resampled within each generator."""
    sub = A11.subsets(VT)
    y, scn = VT["label"].to_numpy(), VT["scenario"].to_numpy()
    reals = np.flatnonzero(y == 0)
    draws = {lab: [] for lab in contrasts}
    for _ in range(B):
        picks = {lab: rng.integers(0, len(seeds), len(seeds)) for lab, (_, _, seeds) in contrasts.items()}
        rr = rng.choice(reals, len(reals))
        parts = {}
        for g, (f, r) in sub.items():
            keep = rr[np.isin(scn[rr], np.unique(scn[r]))]
            parts[g] = (rng.choice(f, len(f)), keep)
        cache = {}

        def macro(c):
            s = VT[c].to_numpy(float)
            return float(np.mean([fast_auc(np.r_[np.ones(len(ff)), np.zeros(len(rk))], np.r_[s[ff], s[rk]])
                                  for ff, rk in parts.values()]))
        for lab, (a, b, seeds) in contrasts.items():
            vals = []
            for i in picks[lab]:
                s = seeds[i]
                for c in (col(a, s), col(b, s)):
                    if c not in cache:
                        cache[c] = macro(c)
                vals.append(cache[col(a, s)] - cache[col(b, s)])
            draws[lab].append(float(np.mean(vals)))
    return draws


def q3(held, ood, uadfv, VT, ok):
    rng = np.random.default_rng(SEED)
    plan = {
        "3-OOD": ({"KD - E0 (S1)": ("KD", "E0", S1), "KD - E0 (S6)": ("KD", "E0", S6)}, ok["a7_eval"]),
        "DFD": ({"KD - E0 (S1)": ("KD", "E0", S1), "KD - E0 (S6)": ("KD", "E0", S6),
                 "EffB0 - E0": ("EffB0", "E0", S1), "MNV3 - E0": ("MNV3", "E0", S1)}, ok["DFD"]),
        "WildDF": ({"KD - E0 (S1)": ("KD", "E0", S1), "KD - E0 (S6)": ("KD", "E0", S6),
                    "EffB0 - E0": ("EffB0", "E0", S1), "MNV3 - E0": ("MNV3", "E0", S1)}, ok["WildDF"]),
        "UADFV": ({"KD - E0 (S1)": ("KD", "E0", S1), "EffB0 - E0": ("EffB0", "E0", S1)}, ok["UADFV"]),
        "DF26": ({"KD - E0 (S1)": ("KD", "E0", S1), "KD - E0 (S6)": ("KD", "E0", S6),
                  "EffB0 - E0": ("EffB0", "E0", S1), "MNV3 - E0": ("MNV3", "E0", S1)}, ok["DF26"]),
    }
    out = {}
    for cohort, (contrasts, run) in plan.items():
        if not run:
            out[cohort] = "not run: pre-flight failed or file missing"
            continue
        if cohort == "DF26":
            pc = A11.per_checkpoint(VT, [c for c in VT.columns if COL.match(c)], A11.subsets(VT))
            score = {c: v["macro"] for c, v in pc.items()}
            draws = boot_df26(VT, contrasts, rng)
        else:
            tables = [ood[d] for d in OOD] if cohort == "3-OOD" else [uadfv if cohort == "UADFV" else held[cohort][0]]
            score = {c: mean_auc(tables, c) for c in tables[0].columns if COL.match(c)}
            draws = boot_cohort(tables, mean_auc, contrasts, rng)
        out[cohort] = {}
        for lab, (a, b, seeds) in contrasts.items():
            seed_only = t90([score[col(a, s)] - score[col(b, s)] for s in seeds])
            two = pct90(draws[lab])
            same = two["reading"] == seed_only["reading"] and two["excludes_zero"] == seed_only["excludes_zero"]
            out[cohort][lab] = {"seed_only_t90": seed_only, "two_level_pct90": two,
                                "published_reading": "unchanged" if same else "changed"}
    return out


# ------------------------------------------------------------------ Q4
def q4(held, VT, ok):
    out = {}
    for ds in COHORTS:
        if not ok[ds]:
            out[ds] = "not run: pre-flight failed or file missing"
            continue
        vt = held[ds][0]
        au = lambda c: fast_auc(vt["label"].to_numpy(), vt[c].to_numpy(float))  # noqa: E731
        e0 = {s: au(col("E0", s)) for s in S1}
        o7_seeds = [au(col("E0-W", s)) - e0[s] for s in S1]
        o7 = float(np.mean(o7_seeds))
        o6 = float(np.mean([au(col("E0", s)) for s in S6]) - np.mean(list(e0.values())))
        kd = t90([au(col("KD", s)) - e0[s] for s in S1])
        r = {"offset_S7_paired": {"o_c": o7, "per_seed": o7_seeds, "t90": t90(o7_seeds)},
             "offset_S6_unpaired": o6, "KD - E0 (S1)": kd}
        for bb in ("EffB0", "MNV3"):
            raw = [au(col(bb, s)) - e0[s] for s in S1]
            r[f"{bb} - E0"] = {"raw": t90(raw), "corrected_S7": t90([d - o7 for d in raw]),
                               "corrected_S6": t90([d - o6 for d in raw])}
            if ds == "WildDF":
                c = r[f"{bb} - E0"]["corrected_S7"]["mean"]
                r[f"{bb} - E0"]["sentence"] = ("stays" if c >= 2 * kd["mean"] else "weakened to comparable")
        out[ds] = r
    if ok["DF26"]:
        pc = A11.per_checkpoint(VT, [c for c in VT.columns if COL.match(c)], A11.subsets(VT))
        m = {c: v["macro"] for c, v in pc.items()}
        o6 = float(np.mean([m[col("E0", s)] for s in S6]) - np.mean([m[col("E0", s)] for s in S1]))
        out["DF26"] = {"offset_S6_unpaired": o6}
        for bb in ("EffB0", "MNV3"):
            raw = [m[col(bb, s)] - m[col("E0", s)] for s in S1]
            out["DF26"][f"{bb} - E0"] = {"raw": t90(raw), "corrected_S6": t90([d - o6 for d in raw])}
    else:
        out["DF26"] = "not run: pre-flight failed or file missing"
    out["UADFV"] = "not run: no S7 or S6 scores on UADFV (as specified)"
    return out


# ------------------------------------------------------------------ Q5
def mde(s_int, k, s_eps=0.76, n=4):
    se = np.sqrt(2 * s_int ** 2 / k + 2 * s_eps ** 2 / (k * n))
    return float((stats.t.ppf(0.95, k - 1) + stats.t.ppf(0.80, k - 1)) * se)


def q5():
    out = {}
    for s in (0, 0.25, 0.50, 0.73, 1.00, 1.12):
        need = next((k for k in range(3, 1001) if mde(s, k) <= 1.74), None)
        out[f"{s:.2f}"] = {"mde": {str(k): mde(s, k) for k in (3, 5, 8, 10)}, "sessions_needed_for_1.74": need}
    a13 = json.loads((HERE / "addendum13.json").read_text(encoding="utf-8"))["q4_mde"]
    for k, v in a13["across_session_mde_n4"].items():
        assert abs(out["0.73"]["mde"][k] - v) < 1e-9, "Q5 does not reproduce Addendum 13 at sigma = 0.73"
    assert out["0.73"]["sessions_needed_for_1.74"] == a13["sessions_needed_for_1.74"]
    return out


# ------------------------------------------------------------------ report
def fmt(e):
    return f"{e['mean']:+.2f} [{e['ci90'][0]:+.2f}, {e['ci90'][1]:+.2f}]"


def table(res):
    L = ["# Addendum 15 (post hoc, exploratory): supplementary table", "",
         "Intervals are 90% and not adjusted for multiplicity. DF26 rows are not transfer claims (every subset fails the confound audit).", ""]
    if isinstance(res["q1"], dict):
        L += ["## Q1. DF26 backbone contrasts under the nine bit-rate specifications", "",
              "| Contrast | " + " | ".join(next(iter(res["q1"].values()))["specifications"]) + " | Reading |",
              "|---|" + "---|" * (len(next(iter(res["q1"].values()))["specifications"]) + 1)]
        for lab, r in res["q1"].items():
            L.append(f"| {lab} | " + " | ".join(fmt(e) for e in r["specifications"].values()) + f" | {r['reading']} |")
        L.append("")
    if isinstance(res["q3"], dict):
        L += ["## Q3. Seed-only and two-level (seeds and test videos) intervals", "",
              "| Cohort | Contrast | Seed-only t | Two-level bootstrap | Reading |", "|---|---|---|---|---|"]
        for coh, d in res["q3"].items():
            if isinstance(d, str):
                L.append(f"| {coh} | — | {d} | | |")
                continue
            for lab, r in d.items():
                t = r["two_level_pct90"]["ci90"]
                L.append(f"| {coh} | {lab} | {fmt(r['seed_only_t90'])} | [{t[0]:+.2f}, {t[1]:+.2f}] | {r['published_reading']} |")
        L.append("")
    L += ["## Q5. Minimum detectable effect (k sessions of 4 seeds per arm)", "",
          "| σ arm×session | k=3 | k=5 | k=8 | k=10 | k for 1.74 |", "|---|---|---|---|---|---|"]
    for s, r in res["q5"].items():
        L.append(f"| {s} | " + " | ".join(f"{r['mde'][k]:.2f}" for k in ("3", "5", "8", "10")) + f" | {r['sessions_needed_for_1.74']} |")
    return "\n".join(L) + "\n"


def main():
    held = {ds: load_heldout(ds) for ds in COHORTS}
    ood, uadfv, VT = load_ood(), load_uadfv(), load_df26()
    bad = preflight(held, ood, uadfv, VT)
    ok = {"a7_eval": passed(bad, "a7_eval"), "UADFV": passed(bad, "UADFV"), "DF26": passed(bad, "DF26")}
    for ds in COHORTS:
        ok[ds] = passed(bad, *(f"{t}/{ds}" for t in ("S1S2", "S5", "S6", "S7")))
    res = {"note": "Addendum 15; exploratory and post hoc; intervals not multiplicity-adjusted",
           "addendum_sha256": (ROOT / "input/ideas/addendum-15.lock").read_text(encoding="utf-8").split()[0],
           "bootstrap": {"draws": B, "seed": SEED}, "preflight": bad,
           "q1": q1(VT) if ok["DF26"] else "not run: pre-flight failed or file missing",
           "q2": q2(VT) if ok["DF26"] else "not run: pre-flight failed or file missing",
           "q3": q3(held, ood, uadfv, VT, ok), "q4": q4(held, VT, ok), "q5": q5()}
    (HERE / "a15_results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    (HERE / "a15_table.md").write_text(table(res), encoding="utf-8")
    print("pre-flight:", {k: ("ok" if not v else f"{len(v)} problem(s)") for k, v in bad.items()})
    print("wrote a15_results.json and a15_table.md")


if __name__ == "__main__":
    main()
