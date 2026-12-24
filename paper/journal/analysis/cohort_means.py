#!/usr/bin/env python3
"""Post-hoc checks on the registered-KD contrasts, computed from released result files (CPU, seconds).

1. DFD TPR at 1% FPR: KD - E0 in the six sessions with registered KD, and the mean of the session estimates.
2. DF26: KD - E0 over eight seeds, split by whether the eight-seed baseline AUROC of a generator is above 50.
Output: cohort_means.json
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
W = ROOT/'work' if (ROOT/'work').is_dir() else None
RES = (lambda k, f: W/f'BAKD_{k}'/'results'/f) if W else (lambda k, f: HERE.parents[2]/'results'/k/f)


def load(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def ci(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return {'mean': x.mean(), 'ci90': [x.mean() - h, x.mean() + h], 'n': len(x)}


review = load(HERE/'cohort_review.json')
tpr = {s: review[f'DFD/{s}']['tpr@0.01']['KD - E0'][0] for s in ('S1', 'S6', 'S7')}
a12 = load(RES('addendum12', 'addendum12_results.json'))['cohort_tpr']['DFD']['tpr@0.01']['contrasts']
tpr['S10'] = a12['KD-D - E0-D']['mean']
a14 = load(RES('addendum14', 'session/addendum14_session_results.json'))['cohorts']['DFD']['tpr@0.01']['contrasts']
tpr['S11'] = a14['KD-N - E0-N']['mean']
a17 = load(RES('addendum17', 'order/addendum17_order_results.json'))['cohorts']['DFD']['tpr@0.01']['contrasts']
tpr['S13'] = a17['KD-O - E0-O']['mean']

runs = load(RES('addendum11', 'addendum11_results.json'))['per_checkpoint']
seeds = (123, 456, 789, 2026, 101, 202, 303, 404)
gens = list(runs['E0#s123@best']['per_generator'])
m = {a: np.array([[runs[f'{a}#s{s}@best']['per_generator'][g] for g in gens] for s in seeds]) for a in ('E0', 'KD')}
above = m['E0'].mean(0) > 50
d = m['KD'] - m['E0']
out = {
    'dfd_tpr_at_1pct_fpr': {'by_session': tpr, 'session_mean': ci(list(tpr.values()))},
    'df26_kd_minus_e0': {
        'all': ci(d.mean(1)),
        'baseline_above_50': {'generators': [g for g, k in zip(gens, above) if k], **ci(d[:, above].mean(1))},
        'baseline_below_50': {'generators': [g for g, k in zip(gens, above) if not k], **ci(d[:, ~above].mean(1))},
    },
}
(HERE/'cohort_means.json').write_text(json.dumps(out, indent=1), encoding='utf-8', newline='\n')
print(json.dumps(out, indent=1))
