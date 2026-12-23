"""Post hoc: sample retention and covariate balance of the DF26 bit-rate adjustments (no scores needed).

Per generator subset: fakes and reals, pairs kept by 1:1 caliper matching on log bit rate (0.25 and 0.50 SD,
same greedy rule as q1_reanalysis.eval_caliper), standardized mean differences (SMD) of log bit rate and log PNG
size before and after matching, and Kish effective sample sizes per class under the clipped IPW weights of
df26_strat_ipw.py, with the weighted SMDs. Reads work/BAKD_addendum11/results/df26_lock.json. Writes
df26_balance.json.
"""
import json
import math
import pathlib
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parents[3] / "work"
sys.path.insert(0, str(WORK / "BAKD_addendum11"))
import addendum11_stats as A11  # noqa: E402

lock = json.loads((WORK / "BAKD_addendum11/results/df26_lock.json").read_text(encoding="utf-8"))
rows = []
for v in lock["videos"]:
    if v["excluded"]:
        continue
    br = v["bytes"] / (v["n_frames"] / v["fps"]) if v["fps"] > 0 and v["n_frames"] > 0 else float("nan")
    rows.append(dict(video=v["key"], label=v["label"], scenario=v["scenario"], generator=v["generator"],
                     log_br=math.log1p(br), log_png=math.log1p(float(np.mean(v["png_bytes"])))))
VT = pd.DataFrame(rows).sort_values("video").reset_index(drop=True)
sub = A11.subsets(VT)


def smd(a, b, wa=None, wb=None):
    wa = np.ones(len(a)) if wa is None else wa
    wb = np.ones(len(b)) if wb is None else wb
    ma, mb = np.average(a, weights=wa), np.average(b, weights=wb)
    va, vb = np.var(a, ddof=1), np.var(b, ddof=1)
    return float((ma - mb) / math.sqrt((va + vb) / 2))


def match(f_idx, r_idx, cal_sd):
    br_f, br_r = VT.loc[f_idx, "log_br"].to_numpy(), VT.loc[r_idx, "log_br"].to_numpy()
    cal = cal_sd * float(np.std(np.concatenate([br_f, br_r]), ddof=1))
    order = sorted(((np.abs(br_r - br_f[i]).min(), i, np.argsort(np.abs(br_r - br_f[i]))) for i in range(len(f_idx))),
                   key=lambda x: x[0])
    used, mf, mr = set(), [], []
    for _, i, o in order:
        for j in o:
            if j not in used and abs(br_f[i] - br_r[j]) <= cal:
                used.add(j); mf.append(f_idx[i]); mr.append(r_idx[j]); break
    return np.array(mf, int), np.array(mr, int)


out = {}
for g, (fi, ri) in sub.items():
    d = dict(n_fake=int(len(fi)), n_real=int(len(ri)))
    for cov in ("log_br", "log_png"):
        d[f"smd_{cov}_raw"] = smd(VT.loc[fi, cov].to_numpy(), VT.loc[ri, cov].to_numpy())
    for cal in (0.25, 0.50):
        mf, mr = match(fi, ri, cal)
        d[f"pairs_{cal}"] = int(len(mf))
        d[f"kept_{cal}"] = len(mf) >= 15
        if len(mf) >= 2:
            for cov in ("log_br", "log_png"):
                d[f"smd_{cov}_match_{cal}"] = smd(VT.loc[mf, cov].to_numpy(), VT.loc[mr, cov].to_numpy())
    idx = np.concatenate([fi, ri])
    y = VT.loc[idx, "label"].to_numpy()
    X = VT.loc[idx, ["log_br", "log_png"]].to_numpy()
    Xs = (X - X.mean(0)) / X.std(0)
    p = np.clip(LogisticRegression(C=1e6, max_iter=1000).fit(Xs, y).predict_proba(Xs)[:, 1], 0.05, 0.95)
    w = np.where(y == 1, 1 / p, 1 / (1 - p))
    for lab, name in ((1, "fake"), (0, "real")):
        ww = w[y == lab]
        d[f"ess_{name}"] = float(ww.sum() ** 2 / (ww ** 2).sum())
    for k, cov in enumerate(("log_br", "log_png")):
        d[f"smd_{cov}_ipw"] = smd(X[y == 1, k], X[y == 0, k], w[y == 1], w[y == 0])
    out[g] = d

summary = {
    "fakes_total": sum(v["n_fake"] for v in out.values()),
    "pairs_total_0.25": sum(v["pairs_0.25"] for v in out.values()),
    "pairs_total_0.5": sum(v["pairs_0.5"] for v in out.values()),
    "subsets_kept_0.25": sum(v["kept_0.25"] for v in out.values()),
    "subsets_kept_0.5": sum(v["kept_0.5"] for v in out.values()),
    "median_abs_smd_br_raw": float(np.median([abs(v["smd_log_br_raw"]) for v in out.values()])),
    "median_abs_smd_br_match_0.25": float(np.median([abs(v["smd_log_br_match_0.25"]) for v in out.values() if v["kept_0.25"]])),
    "median_abs_smd_br_ipw": float(np.median([abs(v["smd_log_br_ipw"]) for v in out.values()])),
    "max_abs_smd_png_match_0.25": float(max(abs(v["smd_log_png_match_0.25"]) for v in out.values() if v["kept_0.25"])),
    "ess_real_range": [min(v["ess_real"] for v in out.values()), max(v["ess_real"] for v in out.values())],
    "ess_fake_range": [min(v["ess_fake"] for v in out.values()), max(v["ess_fake"] for v in out.values())],
}
(HERE / "df26_balance.json").write_text(json.dumps(dict(note="post hoc", summary=summary, per_subset=out), indent=1),
                                       encoding="utf-8")
print(json.dumps(summary, indent=1))
for g, v in out.items():
    print(g, v["n_fake"], v["n_real"], v["pairs_0.25"], v["pairs_0.5"], round(v["smd_log_br_raw"], 2),
          round(v.get("smd_log_br_match_0.25", float("nan")), 2), round(v.get("smd_log_png_match_0.25", float("nan")), 2),
          round(v["ess_fake"], 1), round(v["ess_real"], 1), round(v["smd_log_br_ipw"], 2), round(v["smd_log_png_ipw"], 2))
