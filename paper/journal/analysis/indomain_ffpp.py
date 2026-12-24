#!/usr/bin/env python3
"""In-domain FF++ c23 test metrics (post hoc) at each checkpoint's FF++ validation EER threshold.

Confusion counts are rebuilt exactly from the stored TPR and FPR (Addendum 4 table) and the test-set
size (560 fake, 140 real videos). Fake is the positive class. Differences: seed-paired, 90% t interval.
Run from the repository root; writes indomain_ffpp.json next to this file.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[3] / 'work/BAKD_reanalysis/results/reanalysis_per_checkpoint.csv'
N_FAKE, N_REAL = 560, 140
METRICS = ['Acc', 'Prec', 'Rec', 'F1', 'BAcc', 'FPR', 'AUROC']

d = pd.read_csv(SRC)
d = d[(d.set == 'FFpp_test') & (d.ckpt == 'best')].copy()
tp, fp = d.TPR / 100 * N_FAKE, d.FPR / 100 * N_REAL
assert np.allclose(tp, tp.round(), atol=1e-6) and np.allclose(fp, fp.round(), atol=1e-6)
d['Acc'] = 100 * (tp + N_REAL - fp) / (N_FAKE + N_REAL)
d['Prec'] = 100 * tp / (tp + fp)
d['Rec'] = d.TPR
d['F1'] = 100 * 2 * tp / (2 * tp + fp + N_FAKE - tp)
d['BAcc'] = d.BalAcc
assert np.allclose(d.BalAcc, (d.TPR + 100 - d.FPR) / 2)

out = {}
base = d[d.arm == 'E0'].set_index('seed')
for arm, g in d.groupby('arm'):
    g = g.set_index('seed').sort_index()
    r = dict(seeds=[int(s) for s in g.index], mean={m: float(g[m].mean()) for m in METRICS},
             sd={m: float(g[m].std()) if len(g) > 1 else None for m in METRICS})
    common = [s for s in g.index if s in base.index]
    if arm != 'E0' and len(common) > 1:
        r['minus_E0'] = {}
        for m in METRICS:
            x = (g.loc[common, m] - base.loc[common, m]).to_numpy()
            h = stats.t.ppf(.95, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
            r['minus_E0'][m] = [float(x.mean()), float(x.mean() - h), float(x.mean() + h), len(x)]
    out[arm] = r
    print(f"{arm:22}{len(g)} " + ' '.join(f"{m} {r['mean'][m]:.2f}" for m in METRICS))
    if 'minus_E0' in r:
        print(' ' * 24 + ' '.join(f"{m} {v[0]:+.2f}[{v[1]:.2f},{v[2]:.2f}]" for m, v in r['minus_E0'].items()))
(HERE / 'indomain_ffpp.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')
