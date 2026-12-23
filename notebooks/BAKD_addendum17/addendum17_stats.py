"""Addendum 17 (exploratory) analysis — input/ideas/lightweight-negative-analysis-addendum-17.md.

Part A (--part order): E0-O and KD-O (arm-first order) against E0-N and KD-N (Addendum 14 part B, seed-first) and E0, KD
(S1), all in the same frame files. Primary: E0-O - E0-N on 3-OOD, read by whether the 90 % interval excludes zero.
Parts B and C (--part fp32): E0-F and KD-F (FP32 training, seed 123) against E0-D and KD-D (Addendum 12), and the
MobileCLIP-S0 linear probe (column MCLIP_probe) beside E0-D, KD-D (Addendum 12) and E0, KD (S1); description only.
Reads frame-level prediction files (member, video, label, <arm>#s<seed>@best|@final columns) of the development sets and
the held-out sets; writes addendum17_<part>_results.json and addendum17_<part>_tables.md. Video score = mean frame
probability. 2-OOD = mean of DFDC and DFDC Preview, 3-OOD adds Celeb-DF v2. TPR at a false-positive rate x = interpolated
ROC value at x, threshold on each cohort's reals. Run:
  python addendum17_stats.py --part order|fp32 --pred-dir <eval dir> [--heldout-dir <dir>] [--cost <json>] --out <dir>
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
SEEDS = (123, 456, 789, 2026)
PROBE = 'MCLIP_probe'
COL = re.compile(r'^(?P<arm>[^#@|]+)#s(?P<seed>\d+)@(?P<ck>best|final)$')
ORDER = dict(
    arms=['E0-O', 'KD-O', 'E0-N', 'KD-N', 'E0', 'KD'],
    primary=('E0-O', 'E0-N', 'ood3'),
    secondary=[('E0-O', 'E0-N', 'ood2'), ('KD-O', 'E0-O', 'ood3'), ('KD-O', 'E0-O', 'ood2'), ('KD-O', 'KD-N', 'ood3'),
               ('E0-O', 'E0', 'ood3'), ('KD-O', 'KD', 'ood3')],
    reading={('KD-O', 'E0-O')})                      # the ±1.5 rule applies to KD - E0 only
FP32 = dict(arms=['E0-F', 'KD-F', 'E0-D', 'KD-D', 'E0', 'KD', PROBE],
            pairs=[('E0-F', 'E0-D'), ('KD-F', 'KD-D'), ('KD-F', 'E0-F')],
            probe_refs=['E0-D', 'KD-D', 'E0', 'KD'])


def parse(c):
    if c == PROBE:
        return PROBE, 0, 'best'
    g = COL.match(c)
    return (g['arm'], int(g['seed']), g['ck']) if g else None


def vt(frame):
    cols = [c for c in frame.columns if parse(c)]
    v = frame.groupby(['video', 'label'], as_index=False)[cols].mean()
    assert v.video.nunique() == len(v), 'a video has two labels'
    return v, cols


def tpr_at(y, s, f):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(f, fpr, tpr)) * 100


def by_arm(per_col, ck='best'):
    d = {}
    for c, val in per_col.items():
        p = parse(c)
        if p and p[2] == ck:
            d.setdefault(p[0], {})[p[1]] = val
    return d


def summarise(x, ss, reading):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    lo, hi = m - h, m + h
    out = dict(seeds=list(ss), mean=m, ci90=[lo, hi], excludes_zero=bool(lo > 0 or hi < 0), per_seed=[float(v) for v in x])
    if reading:
        out['reading'] = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
                          else 'harmful' if hi < -MARGIN else 'inconclusive')
    return out


def paired(d, a, b, reading=False):
    if a not in d or b not in d:
        return None
    ss = sorted(set(d[a]) & set(d[b]) & set(SEEDS))
    if len(ss) < 2:
        return None
    return summarise([d[a][s] - d[b][s] for s in ss], ss, reading)


def mean_over(dicts):
    out = {}
    for a in set.intersection(*(set(x) for x in dicts)):
        seeds = set.intersection(*(set(x[a]) for x in dicts))
        out[a] = {s: float(np.mean([x[a][s] for x in dicts])) for s in seeds}
    return out


def load(pred_dir):
    frames = {ds: pd.read_csv(Path(pred_dir)/f'{ds}.csv.gz') for ds in SETS if (Path(pred_dir)/f'{ds}.csv.gz').is_file()}
    vids = {ds: vt(fr) for ds, fr in frames.items()}
    auc = {ck: {ds: by_arm({c: 100 * roc_auc_score(v.label, v[c]) for c in cols}, ck) for ds, (v, cols) in vids.items()}
           for ck in ('best', 'final')}
    agg = {ck: {k: (mean_over([auc[ck][ds] for ds in sets]) if all(ds in auc[ck] for ds in sets) else {})
                for k, sets in (('ood2', OOD2), ('ood3', OOD3))} for ck in auc}
    return frames, auc, agg


def spread(d, arm):
    if arm not in d or not d[arm]:
        return None
    v = np.array(list(d[arm].values()), float)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), n=int(len(v)))


def cohorts(heldout_dir, arms, pairs=(), reading_pairs=()):
    if not heldout_dir or not all((Path(heldout_dir)/f'{n}.csv.gz').is_file() for n in COHORTS):
        return None
    ho = {}
    for n in COHORTS:
        v, cols = vt(pd.read_csv(Path(heldout_dir)/f'{n}.csv.gz'))
        d = by_arm({c: 100 * roc_auc_score(v.label, v[c]) for c in cols})
        e = dict(n_real=int((v.label == 0).sum()), n_fake=int((v.label == 1).sum()),
                 auroc={a: spread(d, a) for a in arms if a in d},
                 contrasts={f'{a} - {b}': paired(d, a, b, (a, b) in reading_pairs) for a, b in pairs})
        for f in FPRS:
            t = by_arm({c: tpr_at(v.label, v[c], f) for c in cols})
            e[f'tpr@{f:g}'] = dict(values={a: spread(t, a) for a in arms if a in t},
                                   contrasts={f'{a} - {b}': paired(t, a, b) for a, b in pairs})
        ho[n] = e
    return ho


def analyse_order(pred_dir, heldout_dir=None):
    P = ORDER
    frames, auc, agg = load(pred_dir)
    key = lambda a, b, m: f'{a} - {b} ({m})'
    rd = lambda a, b: (a, b) in P['reading']
    res = dict(part='order', note='exploratory (addendum 17, part A); paired by seed; video-level AUROC and TPR in points; '
                                  '2-OOD = DFDC + DFDC Preview, 3-OOD adds Celeb-DF v2; the primary contrast is read by '
                                  'whether its 90 % interval excludes zero', arms=P['arms'])
    res['mean_auroc'] = {k: {a: float(np.mean(list(v.values()))) for a, v in agg['best'][k].items() if a in P['arms']}
                         for k in ('ood2', 'ood3')}
    a, b, m = P['primary']
    res['primary'] = {key(a, b, m): paired(agg['best'][m], a, b)}
    p = res['primary'][key(a, b, m)]
    res['primary_reading'] = None if p is None else ('excludes zero' if p['excludes_zero'] else 'includes zero')
    res['secondary'] = {key(a, b, m): paired(agg['best'][m], a, b, rd(a, b)) for a, b, m in P['secondary']}
    allc = [P['primary']] + P['secondary']
    pairs = list(dict.fromkeys((a, b) for a, b, _ in allc))
    res['per_set'] = {ds: {f'{a} - {b}': paired(auc['best'][ds], a, b, rd(a, b)) for a, b in pairs} for ds in auc['best']}
    res['final_epoch'] = {key(a, b, m): paired(agg['final'][m], a, b, rd(a, b)) for a, b, m in allc}
    ho = cohorts(heldout_dir, P['arms'], pairs, P['reading'])
    if ho:
        res['cohorts'] = ho
    return res


def analyse_fp32(pred_dir, heldout_dir=None, cost=None):
    P = FP32
    frames, auc, agg = load(pred_dir)
    res = dict(part='fp32', note='exploratory (addendum 17, parts B and C); description only (one seed for FP32; different '
                                 'architectures for the probe); video-level AUROC and TPR in points', arms=P['arms'])
    sets = {**{ds: auc for ds in auc['best']}, 'ood3': None, 'ood2': None}
    val = lambda ck, k: auc[ck][k] if k in auc[ck] else agg[ck][k]
    fp = {}
    for ck in ('best', 'final'):
        for k in sets:
            d = val(ck, k)
            row = {f'{a}#s123': d.get(a, {}).get(123) for a in ('E0-F', 'KD-F', 'E0-D', 'KD-D')}
            row.update({f'{a} - {b} (s123)': (None if d.get(a, {}).get(123) is None or d.get(b, {}).get(123) is None
                                              else d[a][123] - d[b][123]) for a, b in P['pairs']})
            fp.setdefault(ck, {})[k] = row
    res['fp32'] = fp
    diffs = {}
    for ck in ('best', 'final'):
        ca, cb = f'E0-F#s123@{ck}', f'E0-D#s123@{ck}'
        mx, n = [], 0
        for fr in frames.values():
            if ca in fr and cb in fr:
                x = np.abs(fr[ca].to_numpy(float) - fr[cb].to_numpy(float)); mx.append(x.max()); n += len(x)
        if mx:
            diffs[ck] = dict(frames=n, max_abs_diff=float(max(mx)))
    res['fp32_vs_fp16_frames'] = diffs
    pr = {}
    for k in list(auc['best']) + ['ood3', 'ood2']:
        d = val('best', k)
        e = dict(probe=d.get(PROBE, {}).get(0), refs={a: spread(d, a) for a in P['probe_refs']})
        e['probe_minus_mean'] = {a: (None if e['probe'] is None or e['refs'][a] is None else e['probe'] - e['refs'][a]['mean'])
                                 for a in P['probe_refs']}
        e['probe_vs_range'] = {a: (None if e['probe'] is None or e['refs'][a] is None else
                                   'below' if e['probe'] < e['refs'][a]['min'] else
                                   'above' if e['probe'] > e['refs'][a]['max'] else 'inside') for a in P['probe_refs']}
        pr[k] = e
    res['probe'] = pr
    ho = cohorts(heldout_dir, [PROBE, *P['probe_refs'], 'E0-F', 'KD-F'])
    if ho:
        res['cohorts'] = ho
    if cost:
        res['cost'] = cost
    return res


def fmt(r):
    if not r:
        return '—'
    rd = f'{r["reading"]}, ' if 'reading' in r else ''
    return f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({rd}excl. 0: {r["excludes_zero"]}, n={len(r["seeds"])})'


def num(x, f='{:.2f}'):
    return '—' if x is None else f.format(x)


def sp(s):
    return '—' if not s else f'{s["mean"]:.2f} ({s["min"]:.2f}–{s["max"]:.2f}, n={s["n"]})'


def tables(res):
    if res['part'] == 'order':
        md = ['# Addendum 17, part A: training order (exploratory)', '',
              f'- Primary {next(iter(res["primary"]))}: **{res["primary_reading"]}**', '',
              '| contrast (AUROC, best-val) | Δ [90 % CI] |', '|---|---|']
        md += [f'| {k} | {fmt(v)} |' for k, v in {**res['primary'], **res['secondary']}.items()]
        md += ['', '| arm | 2-OOD | 3-OOD |', '|---|---|---|']
        md += [f'| {a} | {num(res["mean_auroc"]["ood2"].get(a))} | {num(res["mean_auroc"]["ood3"].get(a))} |' for a in res['arms']]
        md += ['', '## Per development set', '', '| contrast | ' + ' | '.join(res['per_set']) + ' |',
               '|---' * (len(res['per_set']) + 1) + '|']
        for k in next(iter(res['per_set'].values()), {}):
            md.append(f'| {k} | ' + ' | '.join(fmt(res['per_set'][ds][k]) for ds in res['per_set']) + ' |')
        md += ['', '## Final epoch', ''] + [f'- {k}: {fmt(v)}' for k, v in res['final_epoch'].items()]
    else:
        md = ['# Addendum 17, parts B and C: FP32 training and the MobileCLIP-S0 probe (exploratory, descriptive)', '',
              '## Part B: FP32 (seed 123), video AUROC', '']
        for ck, rows in res['fp32'].items():
            cols = list(next(iter(rows.values())))
            md += [f'### {ck} checkpoint', '', '| set | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 1) + '|']
            md += [f'| {k} | ' + ' | '.join(num(r[c]) for c in cols) + ' |' for k, r in rows.items()] + ['']
        md += [f'- E0-F vs E0-D frames ({ck}): {d["frames"]} frames, max |Δp| = {d["max_abs_diff"]:.3g}'
               for ck, d in res['fp32_vs_fp16_frames'].items()]
        refs = list(next(iter(res['probe'].values()))['refs'])
        md += ['', '## Part C: MobileCLIP-S0 probe, video AUROC (refs: mean (min–max over seeds))', '',
               '| set | probe | ' + ' | '.join(refs) + ' |', '|---' * (len(refs) + 2) + '|']
        md += [f'| {k} | {num(e["probe"])} | ' + ' | '.join(f'{sp(e["refs"][a])} [{e["probe_vs_range"][a] or "—"}]' for a in refs) + ' |'
               for k, e in res['probe'].items()]
        if 'cost' in res:
            md += ['', '## Cost (batch 1)', '', '```', json.dumps(res['cost'], indent=1), '```']
    if 'cohorts' in res:
        md += ['', '## Independent cohorts', '']
        for n, e in res['cohorts'].items():
            md.append(f'- **{n}** ({e["n_real"]} real, {e["n_fake"]} fake videos); AUROC: '
                      + '; '.join(f'{a} {sp(s)}' for a, s in e['auroc'].items()))
            md += [f'  - AUROC {k}: {fmt(v)}' for k, v in e['contrasts'].items()]
            for f in [k for k in e if k.startswith('tpr@')]:
                md.append(f'  - {f}: ' + '; '.join(f'{a} {sp(s)}' for a, s in e[f]['values'].items()))
                md += [f'  - {f} {k}: {fmt(v)}' for k, v in e[f]['contrasts'].items()]
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--part', required=True, choices=['order', 'fp32'])
    p.add_argument('--pred-dir', required=True); p.add_argument('--heldout-dir'); p.add_argument('--cost')
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    if a.part == 'order':
        res = analyse_order(a.pred_dir, a.heldout_dir)
    else:
        cost = json.loads(Path(a.cost).read_text(encoding='utf-8')) if a.cost and Path(a.cost).is_file() else None
        res = analyse_fp32(a.pred_dir, a.heldout_dir, cost)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/f'addendum17_{a.part}_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/f'addendum17_{a.part}_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
