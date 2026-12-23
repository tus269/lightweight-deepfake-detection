"""Post hoc (not in any addendum): what the pooled KD estimate implies for one new session, and how it depends
on each session. Uses the crossed REML model of a14_reml.py unchanged.

1. 90% prediction interval for the seed-paired KD - E0 gain (3-OOD) of one new session with four paired seeds:
   beta +- t(0.95, sessions - 1) * sqrt(se_beta^2 + 2 sigma_arm_x_session^2 + 2 sigma_resid^2 / 4).
   Seed effects cancel in a paired contrast; the session main effect cancels between arms.
2. Leave-one-session-out refits of the five-session model (Addendum 14 set) and of the six-session set.
Writes a14_prediction.json.
"""
import json
import math
import pathlib

from scipy import stats

import a14_reml as r14

SETS = {"five_sessions_registered": ["A12", "A14B"], "six_sessions_posthoc_add_A17A": ["A12", "A14B", "A17A"]}
NAMES = {"S1": "S1", "S6": "S6", "S7": "S7", "A12": "S10", "A14B": "S11", "A17A": "S13"}


def pred(r, n=4):
    k = r["n_sessions"]
    sd = math.sqrt(r["se_beta_kd"] ** 2 + 2 * r["sigma_arm_x_session"] ** 2 + 2 * r["sigma_resid"] ** 2 / n)
    h = stats.t.ppf(0.95, k - 1) * sd
    return dict(beta=r["beta_kd"], sd_pred=sd, pi90=[r["beta_kd"] - h, r["beta_kd"] + h],
                p_new_session_above_1_5=float(1 - stats.t.cdf((1.5 - r["beta_kd"]) / sd, k - 1)))


def main():
    out = {}
    for name, extra in SETS.items():
        df = r14.table(extra)
        full = r14.fit(df)
        loo = {}
        for s in sorted(df.session.unique()):
            rr = r14.fit(df[df.session != s])
            loo[NAMES.get(s, s)] = dict(beta=rr["beta_kd"], ci90=rr["t_ci90_df_sess"])
        out[name] = dict(prediction=pred(full), leave_one_session_out=loo,
                         kd_gain_by_session={NAMES.get(k, k): v for k, v in full["kd_gain_by_session"].items()})
    p = pathlib.Path(__file__).with_name("a14_prediction.json")
    p.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
