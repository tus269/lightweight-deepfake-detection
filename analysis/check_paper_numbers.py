#!/usr/bin/env python3
"""Recompute the paper's main numbers from the released result files and check them against the paper.

Runs on CPU in seconds, needs only numpy, pandas and scipy:   python analysis/check_paper_numbers.py

1. The held-out lock file and every result file listed in MANIFEST.json match their recorded SHA-256.
2. Table II (3-OOD video AUROC, mean ± sd over confirmatory seeds) and the seed-paired differences from E0 with
   90 % t-intervals (Table I, H2/H3) are recomputed from the unrounded per-checkpoint scores in
   results/paper_run/seed_stats.json; the 3-decimal CSV must agree with them to 0.001.
3. The exploratory addendum differences (Table III) are read from results/addendum/addendum_results.json.
4. The seed-42 retraining, the UADFV contrasts and the latency ratios are read from results/addendum2_seed42 and results/addendum3.
5. The KD contrasts of the later sessions (S6, S9 to S13), the shuffled-logit control and the pooled models are read from the
   addendum result files and paper/journal/analysis; addendum lock files must match their documents.
"""
import hashlib, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.stdout.reconfigure(encoding='utf-8')
RES = Path(__file__).resolve().parent.parent/'results'
PAPER = RES/'paper_run'
LOCK_SHA = '5809dd74d1b485b8ac8994838eddc932b523823d69166843e410cc43446efd6b'
failures = []


def check(ok, msg):
    print(('  OK   ' if ok else '  FAIL ') + msg)
    if not ok:
        failures.append(msg)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


print('1. integrity')
check(sha(PAPER/'heldout_lock.json') == LOCK_SHA, f'held-out lock file hash = {LOCK_SHA[:8]}…')
manifest = json.loads((PAPER/'MANIFEST.json').read_text(encoding='utf-8'))
checked = bad = 0
for key, info in manifest.items():
    f = PAPER/key.split('/', 1)[-1]
    if f.is_file():
        checked += 1
        bad += sha(f) != info['sha256']
check(checked > 0 and bad == 0, f'{checked} result files match MANIFEST.json ({bad} mismatches)')

print('2. Table II and paired differences (confirmatory seeds, best-validation checkpoint, 32 frames)')
run = json.loads((PAPER/'seed_stats.json').read_text(encoding='utf-8'))['per_run']['video32']
csv = pd.read_csv(PAPER/'video_auroc_per_checkpoint.csv').set_index('model')['ood3']
v = {f'{k.split("|")[0]}#s{k.split("|")[1]}@best': x['3-OOD'] for k, x in run.items()
     if k.endswith('|best') and x['status'] == 'confirmatory'}
check(all(abs(csv[m] - v[m]) < 0.001 for m in v), f'video_auroc_per_checkpoint.csv agrees with seed_stats.json for {len(v)} checkpoints')
SEEDS = {'E0': (123, 456, 789, 2026), 'KD': (123, 456, 789, 2026), 'BAKD': (123, 456, 789, 2026),
         'SBI': (123, 456, 789), 'DEG': (123, 456, 789), 'RES320': (123, 456, 789)}
per = {a: np.array([v[f'{a}#s{s}@best'] for s in ss]) for a, ss in SEEDS.items()}
TABLE2 = {'E0': (75.37, 0.45), 'SBI': (77.11, 0.72), 'KD': (78.78, 0.74), 'BAKD': (77.87, 0.88),
          'DEG': (75.23, 0.64), 'RES320': (76.70, 0.25)}
for a, (m, sd) in TABLE2.items():
    check(round(per[a].mean(), 2) == m and round(per[a].std(ddof=1), 2) == sd,
          f'{a:7s} 3-OOD {per[a].mean():.2f} ± {per[a].std(ddof=1):.2f}   (paper {m:.2f} ± {sd:.2f})')
PAIRED = {'KD': (3.41, 2.46, 4.37), 'SBI': (1.91, 0.45, 3.37), 'BAKD': (2.50, 1.50, 3.50),
          'DEG': (0.04, -1.44, 1.51), 'RES320': (1.50, 0.72, 2.28)}
for a, (m, lo, hi) in PAIRED.items():
    d = per[a] - per['E0'][:len(per[a])]
    h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    got = (round(d.mean(), 2), round(d.mean() - h, 2), round(d.mean() + h, 2))
    check(got == (m, lo, hi), f'{a:7s} − E0 {got[0]:+.2f} [{got[1]:.2f}, {got[2]:.2f}]   (paper {m:+.2f} [{lo:.2f}, {hi:.2f}])')

print('3. addendum 1 (exploratory)')
add = json.loads((RES/'addendum'/'addendum_results.json').read_text(encoding='utf-8'))['kd_components']
for name, m in {'KD - E0': 3.41, 'KD-logit - E0': 3.07, 'KD-nogate - E0': 3.90, 'LS - E0': 1.14,
                'KD-logit - KD': -0.34}.items():
    check(round(add[name]['mean'], 2) == m, f'{name:15s} {add[name]["mean"]:+.2f}   (paper {m:+.2f})')

print('4. addenda 2 and 3 (exploratory)')
r2 = json.loads((RES/'addendum2_seed42'/'rerun42_results.json').read_text(encoding='utf-8'))
E0cur = next(r for r in r2['table'] if r['model'] == 'E0-cur@best')['ood3']
eff = r2['checks']['code effect E0-cur - E0-old']
check(round(E0cur, 2) == 74.85 and round(eff, 2) == -3.70, f'seed-42 E0 with the final code {E0cur:.2f}; code effect {eff:+.2f}   (paper 74.85; -3.70)')
f5 = r2['five_seed_kd_minus_e0']
check((round(f5['mean'], 2), round(f5['ci90'][0], 2), round(f5['ci90'][1], 2)) == (3.45, 2.78, 4.13),
      f"five-seed KD - E0 {f5['mean']:+.2f} [{f5['ci90'][0]:.2f}, {f5['ci90'][1]:.2f}]   (paper +3.45 [2.78, 4.13])")
fr = json.loads((RES/'addendum3'/'fresh_results.json').read_text(encoding='utf-8'))
for name, want in {'KD - E0': (0.39, -3.22, 3.99), 'EffB0-KD - EffB0': (4.46, 1.25, 7.67), 'DEG - E0': (5.42, 2.17, 8.68)}.items():
    k = fr['contrasts'][name]
    got = (round(k['mean'], 2), round(k['ci90'][0], 2), round(k['ci90'][1], 2))
    check(got == want, f'UADFV {name} {got[0]:+.2f} [{got[1]:.2f}, {got[2]:.2f}]   (paper {want[0]:+.2f} [{want[1]:.2f}, {want[2]:.2f}])')
check(round(fr['teacher_auc'], 2) == 99.17 and round(fr['mean_auc']['E0'], 2) == 89.94, 'UADFV teacher 99.17, E0 89.94')
SESSIONS = sorted((RES/'addendum3').glob('latency_results_*.json'))
check(len(SESSIONS) == 2, f'two latency sessions present ({len(SESSIONS)})')
WANT = [[14.4, 5.3, 37.0, 16.9], [15.1, 4.1, 37.2, 16.4]]
keys = ('MobileNetV4-Conv-Small @224 | torch-cpu', 'MobileNetV4-Conv-Small @224 | onnxruntime-cpu',
        'EfficientNet-b0 @224 | torch-cpu', 'EfficientNet-b0 @224 | onnxruntime-cpu')
for i, f in enumerate(SESSIONS):
    lat = json.loads(f.read_text(encoding='utf-8'))
    rt = lat['ratio_effb0_over_mnv4_224']
    check(round(rt['torch-cpu']['median'], 1) == 2.5 and round(rt['onnxruntime-cpu']['median'], 1) == 4.0,
          f"session {i + 1}: ratio EffB0/MobileNetV4 PyTorch {rt['torch-cpu']['median']:.2f}, ONNX Runtime {rt['onnxruntime-cpu']['median']:.2f}   (paper 2.5 and 4.0)")
    ms = {k: v['median_ms'] for k, v in lat['results'].items()}
    check([round(ms[k], 1) for k in keys] == WANT[i], f'session {i + 1}: medians {WANT[i]} ms (MobileNetV4 PyTorch / ORT, EfficientNet-b0 PyTorch / ORT)')
ms2 = [{k: v['median_ms'] for k, v in json.loads(f.read_text(encoding='utf-8'))['results'].items()} for f in SESSIONS]
worst = max(abs(ms2[1][k] - ms2[0][k]) / ms2[0][k] for k in ms2[0] if 'onnxruntime-cpu' in k)
check(round(100 * worst) == 28, f'largest ONNX Runtime difference between sessions {100 * worst:.0f} %   (paper: up to 28 %)')

print('5. later sessions, pooled estimates and addendum locks (exploratory)')


def load(p):
    return json.loads((RES/p).read_text(encoding='utf-8'))


def same(c, want, label):
    got = (round(c['mean'], 2), round(c['ci90'][0], 2), round(c['ci90'][1], 2))
    check(got == want, f'{label} {got[0]:+.2f} [{got[1]:.2f}, {got[2]:.2f}]   (paper {want[0]:+.2f} [{want[1]:.2f}, {want[2]:.2f}])')


a10, a12 = (load(f'addendum{n}/addendum{n}_results.json')['contrasts_3ood'] for n in (10, 12))
a16 = load('addendum16/addendum16_results.json')['primary']
same(load('addendum7/addendum7_results.json')['contrasts_3ood']['KD - E0']['new'], (0.79, -0.94, 2.53), 'S6 KD - E0')
same(a10['KDL-G - E0-S'], (2.35, 1.62, 3.08), 'S9 logit KD, GenD')
same(a10['KDL-FA - E0-S'], (3.21, 1.84, 4.58), 'S9 logit KD, FA')
same(a12['KD-D - E0-D'], (1.31, 0.25, 2.37), 'S10 KD - E0')
same(a12['KDL-G-D - E0-D'], (2.40, 1.37, 3.43), 'S10 logit KD, GenD')
same(load('addendum14/session/addendum14_session_results.json')['primary']['KD-N - E0-N (ood3)'], (2.00, -0.71, 4.72), 'S11 KD - E0')
same(load('addendum14/controls/addendum14_controls_results.json')['primary']['KDL-G-D - SHUF-D (ood2)'], (1.92, 1.37, 2.48),
     'S10 logit KD - shuffled, 2-OOD')
same(a16['KDL-FF - E0-D (ood3)'], (0.66, -0.08, 1.40), 'S12 FF++-only teacher - E0')
same(load('addendum17/order/addendum17_order_results.json')['secondary']['KD-O - E0-O (ood3)'], (1.93, 0.76, 3.09), 'S13 KD - E0')
JA = RES.parent/'paper'/'journal'/'analysis'
reml = json.loads((JA/'a14_reml.json').read_text(encoding='utf-8'))
for key, want, label in (('three_sessions_S1_S6_S7', (1.74, -0.21, 3.69), 'three-session model'),
                         ('five_sessions_registered', (1.71, 0.89, 2.52), 'five-session model'),
                         ('six_sessions_posthoc_add_A17A', (1.74, 1.10, 2.38), 'six-session model')):
    same(dict(mean=reml[key]['beta_kd'], ci90=reml[key]['t_ci90_df_sess']), want, label)
by = reml['five_sessions_registered']['kd_gain_by_session']
d = np.array([x for k, x in by.items() if k != 'S1'])
h = stats.t.ppf(0.95, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
same(dict(mean=d.mean(), ci90=(d.mean() - h, d.mean() + h)), (1.28, 0.66, 1.90), 'four replications')
for f in sorted((RES.parent/'preregistration').glob('addendum-*.lock')):
    want, name = f.read_text(encoding='utf-8').splitlines()[0].split(' *')
    check(sha(f.parent/Path(name).name) == want, f'{f.name} matches {Path(name).name}')

print('\nALL CHECKS PASSED' if not failures else f'\n{len(failures)} CHECK(S) FAILED')
sys.exit(1 if failures else 0)
