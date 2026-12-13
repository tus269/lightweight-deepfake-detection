"""Addendum 14, part C (exploratory): perturbation stress test — input/ideas/lightweight-negative-analysis-addendum-14.md.

Reads <stress dir>/<set>.csv.gz (member, video, label, <arm>#s<seed>@best|<condition> columns; 8 frames per video) and
writes addendum14_stress_results.json and addendum14_stress_tables.md. Video score = mean frame probability. Per arm and
condition: mean over seeds of the 2-OOD and 3-OOD AUROC and of the drop from clean; paired by seed: KD − E0,
EffB0-KD − EffB0 and MNV3-KD − MNV3 under each condition (90 % t-intervals; ±1.5 reading for KD − E0 only). Run:
  python addendum14_stress_stats.py --stress-dir <dir> --out <dir>
"""
import argparse, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

OOD3 = ['CelebDFv2', 'DFDC', 'DFDCP']
OOD2 = ['DFDC', 'DFDCP']
ARMS = ['E0', 'KD', 'EffB0', 'EffB0-KD', 'MNV3', 'MNV3-KD']
CONDITIONS = ['clean', 'jpeg90', 'jpeg70', 'jpeg50', 'blur1', 'blur2', 'blur3',
              'noise5', 'noise10', 'noise20', 'down2', 'down3', 'down4']
PAIRS = [('KD', 'E0'), ('EffB0-KD', 'EffB0'), ('MNV3-KD', 'MNV3')]
MARGIN = 1.5
COL = re.compile(r'^(?P<arm>[^#@|]+)#s(?P<seed>\d+)@best\|(?P<cond>[a-z0-9]+)$')


def summarise(x, ss, reading):
    x = np.asarray(x, float)
    m = float(x.mean()); h = float(stats.t.ppf(0.95, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    out = dict(seeds=list(ss), mean=m, ci90=[m - h, m + h], excludes_zero=bool(m - h > 0 or m + h < 0),
               per_seed=[float(v) for v in x])
    if reading:
        lo, hi = m - h, m + h
        out['reading'] = ('beneficial' if lo > MARGIN else 'equivalent' if (lo > -MARGIN and hi < MARGIN)
                          else 'harmful' if hi < -MARGIN else 'inconclusive')
    return out


def analyse(stress_dir):
    auc = {}                                         # auc[ds][cond][arm][seed]
    for ds in OOD3:
        p = Path(stress_dir)/f'{ds}.csv.gz'
        if not p.is_file():
            continue
        fr = pd.read_csv(p)
        cols = [c for c in fr.columns if COL.match(c)]
        v = fr.groupby(['video', 'label'], as_index=False)[cols].mean()
        assert v.video.nunique() == len(v), f'{ds}: a video has two labels'
        for c in cols:
            g = COL.match(c)
            auc.setdefault(ds, {}).setdefault(g['cond'], {}).setdefault(g['arm'], {})[int(g['seed'])] = \
                100 * roc_auc_score(v.label, v[c])
    res = dict(note='exploratory (addendum 14, part C); 8 frames per video; video-level AUROC in points',
               sets=sorted(auc), conditions=[c for c in CONDITIONS if any(c in auc[d] for d in auc)])

    def agg(sets, cond):
        """{arm: {seed: mean AUROC over sets}} for arm/seed pairs present in every set."""
        if not all(ds in auc and cond in auc[ds] for ds in sets):
            return {}
        out = {}
        for a in set.intersection(*(set(auc[ds][cond]) for ds in sets)):
            ss = set.intersection(*(set(auc[ds][cond][a]) for ds in sets))
            out[a] = {s: float(np.mean([auc[ds][cond][a][s] for ds in sets])) for s in ss}
        return out

    res['auroc'] = {}
    for name, sets in (('ood3', OOD3), ('ood2', OOD2), *((ds, [ds]) for ds in OOD3)):
        clean = agg(sets, 'clean'); tab = {}
        for cond in res['conditions']:
            d = agg(sets, cond)
            tab[cond] = {a: dict(mean=float(np.mean(list(d[a].values()))),
                                 drop_from_clean=float(np.mean([clean[a][s] - d[a][s] for s in d[a] if s in clean.get(a, {})]))
                                 if a in clean else None, n_seeds=len(d[a])) for a in ARMS if a in d}
        res['auroc'][name] = tab
    res['contrasts_ood3'] = {}
    for cond in res['conditions']:
        d = agg(OOD3, cond); row = {}
        for a, b in PAIRS:
            if a in d and b in d:
                ss = sorted(set(d[a]) & set(d[b]))
                if len(ss) >= 2:
                    row[f'{a} - {b}'] = summarise([d[a][s] - d[b][s] for s in ss], ss, reading=(a, b) == ('KD', 'E0'))
        res['contrasts_ood3'][cond] = row
    return res


def fmt(r):
    if not r:
        return '—'
    rd = f'{r["reading"]}, ' if 'reading' in r else ''
    return f'{r["mean"]:+.2f} [{r["ci90"][0]:.2f}, {r["ci90"][1]:.2f}] ({rd}n={len(r["seeds"])})'


def tables(res):
    md = ['# Addendum 14, part C — perturbation stress test (exploratory)', '']
    tab = res['auroc'].get('ood3', {})
    md += ['## Mean 3-OOD AUROC over seeds (drop from clean in brackets)', '',
           '| condition | ' + ' | '.join(ARMS) + ' |', '|---' * (len(ARMS) + 1) + '|']
    for cond, row in tab.items():
        cells = []
        for a in ARMS:
            r = row.get(a)
            cells.append('—' if r is None else f'{r["mean"]:.2f}' + ('' if r['drop_from_clean'] is None else f' ({r["drop_from_clean"]:+.2f})'))
        md.append(f'| {cond} | ' + ' | '.join(cells) + ' |')
    md += ['', '## Paired contrasts by seed, 3-OOD', '', '| condition | ' + ' | '.join(f'{a} − {b}' for a, b in PAIRS) + ' |',
           '|---' * (len(PAIRS) + 1) + '|']
    for cond, row in res['contrasts_ood3'].items():
        md.append(f'| {cond} | ' + ' | '.join(fmt(row.get(f'{a} - {b}')) for a, b in PAIRS) + ' |')
    return '\n'.join(md) + '\n'


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument('--stress-dir', required=True); p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    res = analyse(a.stress_dir)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out/'addendum14_stress_results.json').write_text(json.dumps(res, indent=1, default=float), encoding='utf-8')
    (out/'addendum14_stress_tables.md').write_text(tables(res), encoding='utf-8')
    print(tables(res))


if __name__ == '__main__':
    main()
