"""Addendum 14 part B: crossed REML refit over five sessions with identical code.

Sessions S1, S6, S7 (as in q1_reanalysis.py), the Addendum 12 session (E0-D, KD-D, deterministic kernels)
and the Addendum 14 part B session (E0-N, KD-N). The model is unchanged: arm fixed, (1|seed) + (1|session)
+ (1|arm:session), 90% t-interval on df = sessions - 1. The minimum detectable effect is recomputed as in
Addendum 13 from the refitted arm x session and residual SDs.

Post hoc (not in Addendum 14): a six-session sensitivity fit adding Addendum 17 part A (E0-O, KD-O).

Per-seed values of the new sessions are S1 values plus the per-seed session-drift deltas stored in each
addendum's results JSON on Drive (seeds 123, 456, 789, 2026, 3-OOD video AUROC, best-validation checkpoint):
  addendum12_results.json       session_drift_3ood  "E0-D - E0", "KD-D - KD"
  addendum14_session_results.json session_drift     "E0-N - E0 (ood3)", "KD-N - KD (ood3)"
  addendum17_order_results.json secondary           "E0-O - E0 (ood3)", "KD-O - KD (ood3)"
"""
import json
import math
import pathlib

import numpy as np
import pandas as pd
from scipy import stats

import q1_reanalysis as q1

SEEDS = [123, 456, 789, 2026]
DRIFT = {
    "A12": {"E0": [1.6706461291231278, 0.8771255613112601, 0.8999461954219186, 1.8678924994802202],
            "KD": [-0.8168965460492359, -0.698014319329971, -0.26056377411168796, -1.3106828495797345]},
    "A14B": {"E0": [1.7444939770607846, 0.7506096615237539, -0.10016698239704169, 2.843930575047466],
             "KD": [-0.10368259740357644, 0.5746411263296238, 1.059593341642369, -1.93223581442777]},
    "A17A": {"E0": [1.5759134698363937, 1.8567191438379496, 0.6626062558239312, 1.4514616071882358],
             "KD": [-1.1658809006781752, -0.44744105822960023, 1.7030632334940492, -0.48741439467025316]},
}


def table(extra):
    runs, _ = q1.build_run_table()
    base = runs[runs["matched"]][["session", "seed", "arm", "kd", "y"]].copy()
    s1 = base[base["session"] == "S1"].set_index(["arm", "seed"])["y"]
    rows = []
    for sess in extra:
        for arm, kd in (("E0", 0), ("KD", 1)):
            for i, sd in enumerate(SEEDS):
                rows.append(dict(session=sess, seed=sd, arm=arm, kd=kd, y=float(s1[(arm, sd)]) + DRIFT[sess][arm][i]))
    return pd.concat([base, pd.DataFrame(rows)], ignore_index=True)


def mde(s_int, s_eps, n=4):
    out, need = {}, None
    for k in range(3, 41):
        se = math.sqrt(2 * s_int ** 2 / k + 2 * s_eps ** 2 / (k * n))
        m = float((stats.t.ppf(0.95, k - 1) + stats.t.ppf(0.80, k - 1)) * se)
        if k in (3, 5, 8, 10):
            out[str(k)] = m
        if need is None and m <= 1.74:
            need = k
    return out, need


def fit(df):
    r = q1.fit_crossed_reml(df, arm_specific=False)
    r = {k: v for k, v in r.items() if not k.startswith("_")}
    r["mde_k_sessions"], r["sessions_needed_for_1.74"] = mde(r["sigma_arm_x_session"], r["sigma_resid"])
    r["kd_gain_by_session"] = {s: float(g[g.kd == 1].y.mean() - g[g.kd == 0].y.mean()) for s, g in df.groupby("session")}
    r["e0_mean_by_session"] = {s: float(g[g.kd == 0].y.mean()) for s, g in df.groupby("session")}
    gains = np.array(list(r["kd_gain_by_session"].values()))
    half = stats.t.ppf(0.95, len(gains) - 1) * gains.std(ddof=1) / math.sqrt(len(gains))
    r["session_means_t90"] = [float(gains.mean()), float(gains.mean() - half), float(gains.mean() + half)]
    return r


def main():
    out = {
        "three_sessions_S1_S6_S7": fit(table([])),
        "five_sessions_registered": fit(table(["A12", "A14B"])),
        "six_sessions_posthoc_add_A17A": fit(table(["A12", "A14B", "A17A"])),
    }
    path = pathlib.Path(__file__).with_name("a14_reml.json")
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    for k, v in out.items():
        print(k, json.dumps({x: v[x] for x in ("n_sessions", "beta_kd", "t_ci90_df_sess", "sigma_session",
                                              "sigma_arm_x_session", "sigma_resid", "mde_k_sessions",
                                              "sessions_needed_for_1.74", "kd_gain_by_session",
                                              "e0_mean_by_session")}, indent=None))


if __name__ == "__main__":
    main()
