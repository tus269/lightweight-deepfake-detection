#!/usr/bin/env python3
"""Post-hoc checks for the fifth external review of the IEEE Access version (no checkpoint is rescored).

1. Rank correlation of development and cohort gains within the five S1 levers, with the registered three seeds and
   with the four seeds used in Table 9 and Fig. 4.
2. 2-OOD (DFDC, DFDCP) contrasts of S10 missing from the teacher-control table.
3. Five-session KD gain from a REML model on seed-paired differences (random session and seed intercepts), which does
   not force a non-negative covariance between the arms across sessions.
4. S12 seed 123 against the baseline trained on its own machine.
5. Holm adjustment over the three H2 levers (one-sided test against +1.5).

Run from this folder with DRIVE_CACHE=drive_cache; writes review_round5.json."""
import json
import math
import pathlib

import numpy as np
from scipy import optimize, stats

import a14_reml

HERE = pathlib.Path(__file__).resolve().parent
WORK = HERE.parents[3] / "work"
LEVERS = ["SBI", "KD", "BAKD", "DEG", "RES320"]


def load(p):
    return json.loads(pathlib.Path(p).read_text(encoding="utf-8"))


def t90(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / math.sqrt(len(x))
    return dict(mean=float(x.mean()), ci90=[float(x.mean() - h), float(x.mean() + h)], per_seed=x.tolist())


def rank_within_s1():
    d = load(HERE / "posthoc.json")["dev_vs_cohort"]
    held = load(WORK / "BAKD_eval" / "paper_results" / "heldout_results.json")["paired_vs_E0"]
    dev = [d["dev_delta"][a] for a in LEVERS]
    out = {}
    for ds in ("DFD", "WildDF"):
        out[ds] = dict(table9_four_seeds=float(stats.spearmanr(dev, [d["cohort_delta"][ds][a] for a in LEVERS])[0]),
                       registered_seeds=float(stats.spearmanr(dev, [held[a][ds]["delta_pp"] for a in LEVERS])[0]))
    return out


def ood2_contrasts():
    a12 = load(WORK / "BAKD_addendum12/results/addendum12_results.json")["contrasts_per_set"]
    a14 = load(WORK / "BAKD_addendum14/results/controls/addendum14_controls_results.json")
    two = lambda c: np.mean([a12[s][c]["per_seed"] for s in ("DFDC", "DFDCP")], axis=0)  # noqa: E731
    kdl = np.array(a14["secondary"]["KDL-G-D - E0-D (ood2)"]["per_seed"])
    kd = np.array(a14["primary"]["KD-D - E0-D (ood2)"]["per_seed"])
    return {"KDL-G-D - KD-D": t90(kdl - kd), "KDL-TA-D - KDL-G-D": t90(two("KDL-TA-D - KDL-G-D")),
            "KD-CV-D - KD-D": t90(two("KD-CV-D - KD-D"))}


def reml_differences(extra):
    w = a14_reml.table(extra).pivot_table(index=["session", "seed"], columns="arm", values="y").reset_index()
    y = (w.KD - w.E0).to_numpy()
    n, k = len(y), w.session.nunique()
    S, Z = (np.equal.outer(w[c].to_numpy(), w[c].to_numpy()).astype(float) for c in ("session", "seed"))
    one = np.ones(n)

    def nll(v):
        V = v[0] * S + v[1] * Z + v[2] * np.eye(n)
        Vi = np.linalg.inv(V)
        a = one @ Vi @ one
        b = one @ Vi @ y / a
        r = y - b
        return 0.5 * (np.linalg.slogdet(V)[1] + math.log(a) + r @ Vi @ r), b, a ** -0.5

    fits = [optimize.minimize(lambda v: nll(v)[0], i, bounds=[(0, None), (0, None), (1e-6, None)])
            for i in ([0.5, 0.1, 1], [1, 0.5, 0.5], [0.1, 0.1, 2])]
    best = min(fits, key=lambda f: f.fun)
    _, b, se = nll(best.x)
    h = stats.t.ppf(0.95, k - 1) * se
    m = w.groupby("session")[["E0", "KD"]].mean()
    return dict(n_pairs=n, n_sessions=int(k), beta=float(b), ci90=[float(b - h), float(b + h)],
                sd_session_seed_resid=np.sqrt(best.x).tolist(), cov_session_means=float(np.cov(m.E0, m.KD)[0, 1]))


def s12_own_machine():
    a16 = load(WORK / "BAKD_addendum16/results/addendum16_results.json")
    a14 = load(WORK / "BAKD_addendum14/results/controls/addendum14_controls_results.json")
    base = a14["mean_auroc"]["ood3"]["E0-DX"]  # seed 123 on the S10 machine (identical to E0-D seed 123)
    student = base + a16["primary"]["KDL-FF - E0-D (ood3)"]["per_seed"][0]
    # E0-DX is the seed-123 baseline of the S10 machine; its WildDF mean is printed in addendum14_controls_tables.md
    w = a16["cohorts"]["WildDF"]
    wild = 63.83 + w["auroc"]["KDL-FF - E0-D"]["per_seed"][0]
    return dict(ood3=dict(student=student, own_baseline=a16["mean_auroc"]["ood3"]["E0-DY"],
                          gain=student - a16["mean_auroc"]["ood3"]["E0-DY"]),
                WildDF=dict(student=wild, own_baseline=w["mean_auroc"]["E0-DY"], gain=wild - w["mean_auroc"]["E0-DY"]))


def h2_holm():
    # printed S1 estimates (mean, lower 90% bound, n)
    p = {}
    for a, (m, lo, n) in dict(SBI=(1.91, 0.45, 3), KD=(3.41, 2.46, 4), BAKD=(2.50, 1.4999, 4)).items():
        se = (m - lo) / stats.t.ppf(0.95, n - 1)
        p[a] = float(stats.t.sf((m - 1.5) / se, n - 1))
    adj, run = {}, 0.0
    for i, a in enumerate(sorted(p, key=p.get)):
        run = max(run, min(1.0, (len(p) - i) * p[a]))
        adj[a] = run
    return dict(p_above_margin=p, p_holm=adj)


if __name__ == "__main__":
    out = dict(rank_within_s1=rank_within_s1(), ood2_s10=ood2_contrasts(),
               reml_seed_paired_differences={"S1,S6,S7": reml_differences([]),
                                             "five_sessions": reml_differences(["A12", "A14B"]),
                                             "six_sessions": reml_differences(["A12", "A14B", "A17A"])},
               s12_seed123_own_machine=s12_own_machine(), h2_holm=h2_holm())
    (HERE / "review_round5.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))
