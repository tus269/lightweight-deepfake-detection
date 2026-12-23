"""Synthetic checks of a15_rescoring.py (no Drive data needed): python -m pytest -q test_a15_rescoring.py"""
import os
import pathlib
import sys
import tempfile

import numpy as np
import pandas as pd

HERE = pathlib.Path(__file__).resolve().parent
TMP = pathlib.Path(tempfile.mkdtemp())
os.environ["DRIVE_CACHE"] = str(TMP)
os.environ["A15_BOOT"] = "200"
sys.path.insert(0, str(HERE))
import a15_rescoring as A  # noqa: E402


def frames(nv, cols, rng, shift=None):
    rows = []
    for v in range(nv):
        y = v % 2
        for k in range(3):
            r = dict(member=f"x/{v}/{k}.png", video=f"x/{v}", label=y)
            for c in cols:
                r[c] = float(1 / (1 + np.exp(-(rng.normal() + (shift or {}).get(c, 1.0) * y))))
            rows.append(r)
    return pd.DataFrame(rows)


def test_q5_reproduces_addendum13():
    r = A.q5()
    assert r["0.00"]["mde"]["3"] < r["1.12"]["mde"]["3"]
    assert r["0.73"]["sessions_needed_for_1.74"] == 5


def test_q1_reading_rule():
    e = lambda m, lo, hi: {"mean": m, "ci90": [lo, hi]}  # noqa: E731
    assert A.q1_reading({"a": e(1, 0.2, 2), "b": e(2, 0.1, 3)}) == "robust to bit rate"
    assert A.q1_reading({"a": e(1, -0.2, 2), "b": e(2, 0.1, 3)}) == "mixed"
    assert A.q1_reading({"a": e(-1, -2, 0.5), "b": e(2, 0.1, 3)}) == "sign-unstable"
    assert A.q1_reading({"a": e(-1, -2, -0.1), "b": e(-2, -3, -0.5)}) == "robust to bit rate"


def test_heldout_merge_keeps_columns_and_checks_agreement():
    rng = np.random.default_rng(0)
    base = [A.col(a, s) for a in ("E0", "KD", "EffB0") for s in A.S1]
    f1 = frames(40, base, rng)
    for tag, rel in A.HELD_FILES.items():
        (TMP / rel).mkdir(parents=True, exist_ok=True)
        extra = {"S5": "MNV3", "S6": None, "S7": "E0-W"}.get(tag)
        cols = [A.col(extra, s) for s in A.S1] if extra else [A.col(a, s) for a in ("E0", "KD") for s in A.S6]
        f = f1.copy() if tag == "S1S2" else pd.concat([f1[["member", "video", "label", base[0]]],
                                                        frames(40, cols, rng)[cols]], axis=1)
        f.to_csv(TMP / rel / "DFD.csv.gz", index=False)
    vt, src = A.load_heldout("DFD")
    assert set(src.values()) == {"ok"} and len(vt) == 40
    for c in base + [A.col("MNV3", 123), A.col("E0-W", 2026), A.col("KD", 404)]:
        assert c in vt.columns


def test_two_level_bootstrap_is_wider_than_zero_width_and_centred():
    rng = np.random.default_rng(1)
    cols = [A.col(a, s) for a in ("E0", "KD") for s in A.S1]
    shift = {c: (1.5 if c.startswith("KD") else 1.0) for c in cols}
    vt = A.video_table(frames(200, cols, rng, shift), cols)
    d = A.boot_cohort([vt], A.mean_auc, {"KD - E0": ("KD", "E0", A.S1)}, np.random.default_rng(2))["KD - E0"]
    ci = A.pct90(d)["ci90"]
    est = np.mean([A.mean_auc([vt], A.col("KD", s)) - A.mean_auc([vt], A.col("E0", s)) for s in A.S1])
    assert ci[0] < est < ci[1] and ci[1] - ci[0] > 0.5


def test_df26_bootstrap_shares_reals():
    rng = np.random.default_rng(3)
    n = 120
    VT = pd.DataFrame(dict(video=[f"v{i}" for i in range(n)], label=[0] * 40 + [1] * 80,
                           scenario=["a"] * 20 + ["b"] * 20 + ["a"] * 40 + ["b"] * 40,
                           generator=[""] * 40 + ["g1"] * 40 + ["g2"] * 40))
    for a in ("E0", "KD"):
        for s in A.S1:
            VT[A.col(a, s)] = rng.random(n) + 0.3 * VT.label
    d = A.boot_df26(VT, {"KD - E0": ("KD", "E0", A.S1)}, np.random.default_rng(4))["KD - E0"]
    assert len(d) == A.B and np.isfinite(d).all()
