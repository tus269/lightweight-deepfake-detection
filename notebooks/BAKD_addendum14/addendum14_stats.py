"""Addendum 14 (exploratory) analysis of the training parts — input/ideas/lightweight-negative-analysis-addendum-14.md.

Part A (--part controls): SHUF-D, LS-D and E0-DX against the addendum-12 arms E0-D, KD-D and KDL-G-D (same frame files).
Part B (--part session): E0-N and KD-N, one more standard session.
Reads frame-level prediction files (member, video, label, <arm>#s<seed>@best|@final columns) of the development sets and
the held-out sets; writes addendum14_<part>_results.json and addendum14_<part>_tables.md. Video score = mean frame
probability; contrasts are paired by seed (90 % t-intervals, points, ±1.5 reading). 2-OOD = mean of DFDC and DFDC Preview,
3-OOD adds Celeb-DF v2. TPR at a false-positive rate x = interpolated ROC value at x, threshold on each cohort's reals. Run:
  python addendum14_stats.py --part controls|session --pred-dir <eval dir> [--heldout-dir <dir>] --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve

OOD3 = ['CelebDFv2', 'DFDC', 'DFDCP']
OOD2 = ['DFDC', 'DFDCP']
SETS = ['FFpp_test'] + OOD3
COHORTS = ['DFD', 'WildDF']
FPRS = (0.01, 0.05)
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@|]+)#s(?P<seed>\d+)@(?P<ck>best|final)$')
PARTS = {
    'controls': dict(
        new=['E0-DX', 'SHUF-D', 'LS-D'], ref=['E0-D', 'KD-D', 'KDL-G-D'],
        primary=[('KDL-G-D', 'SHUF-D', 'ood2'), ('KDL-G-D', 'LS-D', 'ood2'), ('KD-D', 'E0-D', 'ood2')],
        secondary=[('KDL-G-D', 'SHUF-D', 'ood3'), ('KDL-G-D', 'LS-D', 'ood3'), ('KD-D', 'E0-D', 'ood3'),
                   ('SHUF-D', 'E0-D', 'ood2'), ('SHUF-D', 'E0-D', 'ood3'), ('LS-D', 'E0-D', 'ood2'), ('LS-D', 'E0-D', 'ood3'),
                   ('KDL-G-D', 'E0-D', 'ood2'), ('KDL-G-D', 'E0-D', 'ood3')],
        replicate=('E0-DX', 'E0-D', 123), drift=[]),
    'session': dict(
        new=['E0-N', 'KD-N'], ref=['E0', 'KD'],
        primary=[('KD-N', 'E0-N', 'ood3')],
        secondary=[('KD-N', 'E0-N', 'ood2')],
        replicate=None, drift=[('E0-N', 'E0'), ('KD-N', 'KD')]),
}
SEEDS = (123, 456, 789, 2026)


def vt(frame):
    cols = [c for c in frame.columns if COL.match(c)]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr)) * 100


def summarise(x, ss, reading=True):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = m - h, m + h
    out = dict(seeds=list(ss), mean=m, ci90=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0), per_seed=[float(v) for v in x])
    if reading:
        out['reading'] = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
                          else 'harmful' if hi < -MARGIN else 'inconclusive')
    return out


def by_arm(per_col, ck='best'):
    d = {}
    for c, val in per_col.items():
        g = COL.match(c)
        if g and g['ck'] == ck:
            d.setdefault(g['arm'], {})[int(g['seed'])] = val
    return d


def paired(d, a, b, seeds=SEEDS, reading=True):
    if a not in d or b not in d:
        return None
    ss = sorted(set(d[a]) & set(d[b]) & set(seeds))
    if len(ss) < 2:
        return None
    return summarise([d[a][s] - d[b][s] for s in ss], ss, reading)


def mean_over(dicts):
    out = {}
    for a in set.intersection(*(set(x) for x in dicts)):
        seeds = set.intersection(*(set(x[a]) for x in dicts))
        out[a] = {s: float(np.mean([x[a][s] for x in dicts])) for s in seeds}
    return out


def replicate(frames, a, b, seed):
    """Frame-level identity of two arms on one seed over every development set (determinism across notebooks)."""
    out = {}
    for ck in ('best', 'final'):
        ca, cb = f'{a}#s{seed}@{ck}', f'{b}#s{seed}@{ck}'
        diffs, n = [], 0
        for fr in frames.values():
            if ca in fr and cb in fr:
                d = np.abs(fr[ca].to_numpy(float) - fr[cb].to_numpy(float)); diffs.append(d.max()); n += len(d)
        if diffs:
            out[ck] = dict(frames=n, max_abs_diff=float(max(diffs)), identical=bool(max(diffs) == 0))
    return out


def analyse(part, pred_dir, heldout_dir=None):
    P = PARTS[part]
    arms = P['new'] + P['ref']
    frames = {ds: pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz') for ds in SETS if (Path(pred_dir)/f'{ds}.csv.gz').is_file()}
    vids = {ds: vt(fr) for ds, fr in frames.items()}
    auc = {ck: {ds: by_arm({c: 100 * roc_auc_score(v.label, v[c]) for c in cols}, ck) for ds, (v, cols) in vids.items()}
           for ck in ('best', 'final')}
    agg = {ck: {k: (mean_over([auc[ck][ds] for ds in sets]) if all(ds in auc[ck] for ds in sets) else {})
                for k, sets in (('ood2', OOD2), ('ood3', OOD3))} for ck in auc}
    res = dict(part=part, note='exploratory (addendum 14); paired by seed; video-level AUROC and TPR in points; '
                               '2-OOD = DFDC + DFDC Preview, 3-OOD adds Celeb-DF v2', arms=arms)
    res['mean_auroc'] = {k: {a: float(np.mean(list(v.values()))) for a, v in agg['best'][k].items() if a in arms}
                         for k in ('ood2', 'ood3')}
    res['mean_auroc_per_set'] = {ds: {a: float(np.mean(list(v.values()))) for a, v in auc['best'][ds].items() if a in arms}
                                 for ds in auc['best']}
    key = lambda a, b, m: f'{a} - {b} ({m})'
    res['primary'] = {key(a, b, m): paired(agg['best'][m], a, b) for a, b, m in P['primary']}
    res['primary_readings'] = {k: (v or {}).get('reading') for k, v in res['primary'].items()}
    res['secondary'] = {key(a, b, m): paired(agg['best'][m], a, b) for a, b, m in P['secondary']}
    allc = P['primary'] + P['secondary']
    pairs = list(dict.fromkeys((a, b) for a, b, _ in allc))
    res['per_set'] = {ds: {f'{a} - {b}': paired(auc['best'][ds], a, b) for a, b in pairs} for ds in auc['best']}
    res['final_epoch'] = {key(a, b, m): paired(agg['final'][m], a, b) for a, b, m in allc}
    if P['drift']:
        res['session_drift'] = {key(a, b, m): paired(agg['best'][m], a, b) for a, b in P['drift'] for m in ('ood2', 'ood3')}
    if P['replicate']:
        res['replicate'] = replicate(frames, *P['replicate'])
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in COHORTS):
        ho = {}
        for n in COHORTS:
            v, cols = vt(pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz'))
            d = by_arm({c: 100 * roc_auc_score(v.label, v[c]) for c in cols})
            e = dict(n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()),
                     mean_auroc={a: float(np.mean(list(x.values()))) for a, x in d.items() if a in arms},
                     auroc={f'{a} - {b}': paired(d, a, b) for a, b in pairs})
            for f in FPRS:
                t = by_arm({c: tpr_at(v.label, v[c], f) for c in cols})
                e[f'tpr@{f:g}'] = dict(mean={a: float(np.mean(list(x.values()))) for a, x in t.items() if a in arms},
                                       contrasts={f'{a} - {b}': paired(t, a, b, reading=False) for a, b in pairs})
            ho[n] = e
        res['cohorts'] = ho
    return res


def fmt(r):
    if not r:
        return '—'
    rd = f'{r["reading"]}, ' if 'reading' in r else ''
    return f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({rd}n={len(r["seeds"])})'


def tables(res):
    md = [f'# Addendum 14, part {res["part"]} (exploratory)', '']
    md += [f'- Primary {k}: **{v}**' for k, v in res['primary_readings'].items()]
    md += ['', '| contrast (AUROC, best-val) | Δ [90 % CI] |', '|---|---|']
    md += [f'| {k} | {fmt(v)} |' for k, v in {**res['primary'], **res['secondary']}.items()]
    md += ['', '| arm | 2-OOD | 3-OOD |', '|---|---|---|']
    for a in res['arms']:
        o2, o3 = res['mean_auroc']['ood2'].get(a), res['mean_auroc']['ood3'].get(a)
        if o2 is not None or o3 is not None:
            md.append(f'| {a} | {o2 if o2 is None else round(o2, 2)} | {o3 if o3 is None else round(o3, 2)} |')
    if 'replicate' in res:
        md += ['', '## Determinism across notebooks (frame level, development sets)', '']
        md += [f'- {ck}: {d["frames"]} frames, max |Δp| = {d["max_abs_diff"]:.3g}, identical: {d["identical"]}'
               for ck, d in res['replicate'].items()] or ['- not available']
    md += ['', '## Per development set', '', '| contrast | ' + ' | '.join(res['per_set']) + ' |',
           '|---' * (len(res['per_set']) + 1) + '|']
    for k in next(iter(res['per_set'].values()), {}):
        md.append(f'| {k} | ' + ' | '.join(fmt(res['per_set'][ds][k]) for ds in res['per_set']) + ' |')
    md += ['', '## Final epoch', ''] + [f'- {k}: {fmt(v)}' for k, v in res['final_epoch'].items()]
    if 'session_drift' in res:
        md += ['', '## Session drift (this session minus S1, same seeds)', ''] + [f'- {k}: {fmt(v)}' for k, v in res['session_drift'].items()]
    if 'cohorts' in res:
        md += ['', '## Independent cohorts', '']
        for n, e in res['cohorts'].items():
            md.append(f'- **{n}** ({e["n_real"]} real, {e["n_fake"]} fake videos); mean AUROC '
                      + json.dumps({a: round(x, 2) for a, x in e['mean_auroc'].items()}))
            md += [f'  - AUROC {k}: {fmt(v)}' for k, v in e['auroc'].items()]
            for f in [k for k in e if k.startswith('tpr@')]:
                md += [f'  - {f} {k}: {fmt(v)}' for k, v in e[f]['contrasts'].items()]
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--part', required=True, choices=sorted(PARTS))
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.part, a.pred_dir, a.heldout_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/f'addendum14_{a.part}_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/f'addendum14_{a.part}_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
