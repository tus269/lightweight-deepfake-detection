"""Addendum 16 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-16.md.

KDL-FF, SHUF-FF and E0-DY (this notebook) against the addendum-12 arms E0-D and KDL-G-D (same frame files), and teacher
FF-T (column FFT_teacher) beside GenD (column GenD_teacher). Reads frame-level prediction files (member, video, label,
<arm>#s<seed>@best|@final and teacher columns) of the development sets and the held-out sets; writes
addendum16_results.json and addendum16_tables.md. Video score = mean frame probability; contrasts are paired by seed
(90 % t-intervals, points, ±1.5 reading). 2-OOD = mean of DFDC and DFDC Preview, 3-OOD adds Celeb-DF v2. TPR at a
false-positive rate x = interpolated ROC value at x, threshold on each cohort's reals. Run:
  python addendum16_stats.py --pred-dir <eval dir> [--heldout-dir <dir>] --out <dir>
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
TEACHERS = ['FFT_teacher', 'GenD_teacher']
NEW = ['E0-DY', 'KDL-FF', 'SHUF-FF']
REF = ['E0-D', 'KDL-G-D']
PRIMARY = [('KDL-FF', 'E0-D', 'ood3'), ('KDL-FF', 'E0-D', 'ood2')]
SECONDARY = [('KDL-FF', 'KDL-G-D', 'ood3'), ('KDL-FF', 'KDL-G-D', 'ood2'),
             ('KDL-FF', 'SHUF-FF', 'ood3'), ('KDL-FF', 'SHUF-FF', 'ood2'),
             ('SHUF-FF', 'E0-D', 'ood3'), ('SHUF-FF', 'E0-D', 'ood2'),
             ('KDL-G-D', 'E0-D', 'ood3'), ('KDL-G-D', 'E0-D', 'ood2')]
REPLICATE = ('E0-DY', 'E0-D', 123)
SEEDS = (123, 456, 789, 2026)


def vt(frame, extra=()):
    cols = [c for c in frame.columns if COL.match(c)] + [c for c in extra if c in frame.columns]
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


def reading(res):
    """The reading rule of addendum 16, applied mechanically to the primary contrasts and the teacher table."""
    prim = [res['primary'].get(f'KDL-FF - E0-D ({m})') for m in ('ood3', 'ood2')]
    if any(p is None for p in prim):
        return dict(case='not available', text='a primary contrast is missing')
    if any(p['reading'] == 'beneficial' or p['ci90'][0] > 0 for p in prim):
        return dict(case='gain without benchmark-adjacent teacher',
                    text='a gain appears without a teacher selected on benchmark-adjacent data; this weakens the '
                         'teacher-selection explanation of the gain')
    g = res['secondary'].get('KDL-G-D - E0-D (ood3)')
    t = res['teacher'].get('mean_auroc', {}).get('FFT_teacher', {}).get('ood3')
    e0 = res['mean_auroc']['ood3'].get('E0-D')
    if all(p['reading'] in ('equivalent', 'inconclusive') for p in prim) and g is not None and g['mean'] > 0:
        if t is None or e0 is None:
            return dict(case='not available', text='FF-T or E0-D 3-OOD AUROC is missing')
        if t <= e0:
            return dict(case='not separable', fft_ood3=t, e0_d_ood3=e0,
                        text='leakage through teacher selection and a too-weak teacher cannot be separated '
                             '(FF-T 3-OOD AUROC is at or below the E0-D mean)')
        return dict(case='consistent with teacher selection', fft_ood3=t, e0_d_ood3=e0,
                    text='the result is consistent with a contribution from teacher selection '
                         '(FF-T 3-OOD AUROC is above the E0-D mean)')
    return dict(case='no rule applies', text='none of the pre-specified cases holds; the contrasts are reported as they are')


def analyse(pred_dir, heldout_dir=None):
    arms = NEW + REF
    frames = {ds: pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz') for ds in SETS if (Path(pred_dir)/f'{ds}.csv.gz').is_file()}
    vids = {ds: vt(fr, TEACHERS) for ds, fr in frames.items()}
    raw = {ds: {c: 100 * roc_auc_score(v.label, v[c]) for c in cols} for ds, (v, cols) in vids.items()}
    auc = {ck: {ds: by_arm(r, ck) for ds, r in raw.items()} for ck in ('best', 'final')}
    agg = {ck: {k: (mean_over([auc[ck][ds] for ds in sets]) if all(ds in auc[ck] for ds in sets) else {})
                for k, sets in (('ood2', OOD2), ('ood3', OOD3))} for ck in auc}
    res = dict(note='exploratory (addendum 16); paired by seed; video-level AUROC and TPR in points; '
                    '2-OOD = DFDC + DFDC Preview, 3-OOD adds Celeb-DF v2', arms=arms)
    res['mean_auroc'] = {k: {a: float(np.mean(list(v.values()))) for a, v in agg['best'][k].items() if a in arms}
                         for k in ('ood2', 'ood3')}
    res['mean_auroc_per_set'] = {ds: {a: float(np.mean(list(v.values()))) for a, v in auc['best'][ds].items() if a in arms}
                                 for ds in auc['best']}
    key = lambda a, b, m: f'{a} - {b} ({m})'
    res['primary'] = {key(a, b, m): paired(agg['best'][m], a, b) for a, b, m in PRIMARY}
    res['primary_readings'] = {k: (v or {}).get('reading') for k, v in res['primary'].items()}
    res['secondary'] = {key(a, b, m): paired(agg['best'][m], a, b) for a, b, m in SECONDARY}
    pairs = list(dict.fromkeys((a, b) for a, b, _ in PRIMARY + SECONDARY))
    res['per_set'] = {ds: {f'{a} - {b}': paired(auc['best'][ds], a, b) for a, b in pairs} for ds in auc['best']}
    res['final_epoch'] = {key(a, b, m): paired(agg['final'][m], a, b) for a, b, m in PRIMARY + SECONDARY}
    res['replicate'] = replicate(frames, *REPLICATE)
    # teachers (description only): video AUROC per set and the 2-/3-OOD means
    teach = {t: {ds: raw[ds][t] for ds in raw if t in raw[ds]} for t in TEACHERS}
    res['teacher'] = dict(auroc=teach, mean_auroc={t: {k: float(np.mean([d[ds] for ds in sets]))
                                                       for k, sets in (('ood2', OOD2), ('ood3', OOD3)) if all(ds in d for ds in sets)}
                                                   for t, d in teach.items()})
    if heldout_dir and all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in COHORTS):
        ho = {}
        for n in COHORTS:
            v, cols = vt(pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz'), TEACHERS)
            r = {c: 100 * roc_auc_score(v.label, v[c]) for c in cols}
            d = by_arm(r)
            e = dict(n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()),
                     mean_auroc={a: float(np.mean(list(x.values()))) for a, x in d.items() if a in arms},
                     teacher_auroc={t: r[t] for t in TEACHERS if t in r},
                     auroc={f'{a} - {b}': paired(d, a, b) for a, b in pairs})
            for f in FPRS:
                t = by_arm({c: tpr_at(v.label, v[c], f) for c in cols if COL.match(c)})
                e[f'tpr@{f:g}'] = dict(mean={a: float(np.mean(list(x.values()))) for a, x in t.items() if a in arms},
                                       contrasts={f'{a} - {b}': paired(t, a, b, reading=False) for a, b in pairs})
            ho[n] = e
            for tch in TEACHERS:
                if tch in r:
                    res['teacher']['auroc'].setdefault(tch, {})[n] = r[tch]
        res['cohorts'] = ho
    res['reading'] = reading(res)
    return res


def fmt(r):
    if not r:
        return '—'
    rd = f'{r["reading"]}, ' if 'reading' in r else ''
    return f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({rd}n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 16 (exploratory)', '']
    md += [f'- Primary {k}: **{v}**' for k, v in res['primary_readings'].items()]
    md += [f'- Reading: **{res["reading"]["case"]}**: {res["reading"]["text"]}']
    md += ['', '| contrast (AUROC, best-val) | Δ [90 % CI] |', '|---|---|']
    md += [f'| {k} | {fmt(v)} |' for k, v in {**res['primary'], **res['secondary']}.items()]
    md += ['', '| arm | 2-OOD | 3-OOD |', '|---|---|---|']
    for a in res['arms']:
        o2, o3 = res['mean_auroc']['ood2'].get(a), res['mean_auroc']['ood3'].get(a)
        if o2 is not None or o3 is not None:
            md.append(f'| {a} | {o2 if o2 is None else round(o2, 2)} | {o3 if o3 is None else round(o3, 2)} |')
    sets = sorted({ds for d in res['teacher']['auroc'].values() for ds in d}, key=lambda s: (SETS + COHORTS).index(s)
                  if s in SETS + COHORTS else 99)
    md += ['', '## Teachers (video AUROC, description only)', '', '| teacher | ' + ' | '.join(sets) + ' | 2-OOD | 3-OOD |',
           '|---' * (len(sets) + 3) + '|']
    for t, d in res['teacher']['auroc'].items():
        mo = res['teacher']['mean_auroc'].get(t, {})
        md.append(f'| {t} | ' + ' | '.join(f'{d[s]:.2f}' if s in d else '—' for s in sets)
                  + f' | {mo.get("ood2", float("nan")):.2f} | {mo.get("ood3", float("nan")):.2f} |')
    md += ['', '## Determinism across notebooks (frame level, development sets)', '']
    md += [f'- {ck}: {d["frames"]} frames, max |Δp| = {d["max_abs_diff"]:.3g}, identical: {d["identical"]}'
           for ck, d in res['replicate'].items()] or ['- not available']
    md += ['', '## Per development set', '', '| contrast | ' + ' | '.join(res['per_set']) + ' |',
           '|---' * (len(res['per_set']) + 1) + '|']
    for k in next(iter(res['per_set'].values()), {}):
        md.append(f'| {k} | ' + ' | '.join(fmt(res['per_set'][ds][k]) for ds in res['per_set']) + ' |')
    md += ['', '## Final epoch', ''] + [f'- {k}: {fmt(v)}' for k, v in res['final_epoch'].items()]
    if 'cohorts' in res:
        md += ['', '## Independent cohorts', '']
        for n, e in res['cohorts'].items():
            md.append(f'- **{n}** ({e["n_real"]} real, {e["n_fake"]} fake videos); mean AUROC '
                      + json.dumps({a: round(x, 2) for a, x in e['mean_auroc'].items()})
                      + '; teachers ' + json.dumps({a: round(x, 2) for a, x in e['teacher_auroc'].items()}))
            md += [f'  - AUROC {k}: {fmt(v)}' for k, v in e['auroc'].items()]
            for f in [k for k in e if k.startswith('tpr@')]:
                md += [f'  - {f} {k}: {fmt(v)}' for k, v in e[f]['contrasts'].items()]
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.pred_dir, a.heldout_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum16_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum16_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
