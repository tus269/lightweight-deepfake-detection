"""CPU tests of addendum 14 (no Drive, no GPU).
  1. part A: arm table and run plan (E0-DX = E0 on seed 123 first; SHUF-D = KDL-G-D with the shuffled key; LS-D = E0 + ls)
  2. part A: the shuffled teacher keeps every (label, kind) multiset and the gate coverage, moves the logits, is fixed per
     seed; the seed-matched key; the loss of SHUF-D equals the loss of KDL-G-D given the same logit
  3. part A: the patches (deterministic settings kept, addendum-12 sources read only, cross-notebook replicate, outputs);
     the training cells equal those of addendum 12 except the shuffle and the teacher key
  4. part B: arm table, seed-first order, standard (non-deterministic) kernels, paper sources
  5. part C: perturbations, frame picking, checkpoint lookup, no training cell
  6. addendum14_stats.py (both parts) and addendum14_stress_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum14/test_addendum14.py"""
import json, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, timm
from PIL import Image, ImageFilter
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
SEEDS = (123, 456, 789, 2026)
load = lambda f: json.loads((HERE/f).read_text(encoding='utf-8'))
NB = {k: load(f'MobileNetV4_addendum14_{k}.ipynb') for k in ('controls', 'session', 'stress')}
DRY = {k: load(f'MobileNetV4_addendum14_{k}_dryrun.ipynb') for k in ('controls', 'session', 'stress')}
A12 = json.loads((HERE.parent/'BAKD_addendum12/MobileNetV4_addendum12.ipynb').read_text(encoding='utf-8'))


def cell(nbk, n):
    return ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])


def code_ids(nbk):
    return [c['id'].split('-', 3)[-1] for c in nbk['cells'] if c['cell_type'] == 'code']


def setup_ns(nbk, dry=False):
    s = cell(nbk, 'setup')
    g = {}
    i, j = s.index('CFG = dict('), s.index('TCFG = dict(')
    exec(f'DRY_RUN = {dry}\nSMOKE = {dry}\nARMS_TO_RUN = None\n' + s[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
    plan = {}
    a, b = s.index('ADD_ARMS = ['), s.index('ARMS_TO_RUN = list(')
    exec(s[a:b].replace('if DRY_RUN:', f'if {dry}:'), plan)
    return g['CFG'], g['ARMS'], plan


def test_controls_plan():
    CFG, ARMS, plan = setup_ns(NB['controls'])
    E0, KD = dict(sbi=False, kd=False, gate='none'), dict(sbi=False, kd=True, gate='c')
    assert ARMS['E0-DX'] == ARMS['E0'] == E0 and ARMS['LS-D'] == dict(E0, ls=0.1) == ARMS['LS']
    assert ARMS['SHUF-D'] == dict(ARMS['KDL-G-D'], t_key='t_logit_shuf') and ARMS['KDL-G-D'] == dict(KD, loss=dict(beta=0.0))
    assert CFG['loss'] == dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25)
    assert plan['RUN_PLAN'] == {123: ['E0-DX', 'SHUF-D', 'LS-D'], **{s: ['SHUF-D', 'LS-D'] for s in SEEDS[1:]}}
    assert plan['RUNS'] == [(123, 'E0-DX')] + [(s, a) for s in SEEDS for a in ('SHUF-D', 'LS-D')], plan['RUNS']
    _, _, dplan = setup_ns(DRY['controls'], dry=True)
    assert dplan['RUN_PLAN'] == {123: ['E0', 'KD', 'E0-DX', 'SHUF-D', 'LS-D'], 456: ['E0', 'KD', 'SHUF-D', 'LS-D']}
    assert dplan['RUNS'] == [(123, 'E0'), (123, 'KD'), (456, 'E0'), (456, 'KD'), (123, 'E0-DX'),
                             (123, 'SHUF-D'), (123, 'LS-D'), (456, 'SHUF-D'), (456, 'LS-D')], dplan['RUNS']
    print('PASS test_controls_plan')


def test_shuffle_and_loss():
    nbk = NB['controls']
    ns = dict(torch=torch, nn=nn, np=np, timm=timm, Path=Path)
    exec(cell(nbk, 'core'), ns)
    sh = cell(nbk, 'a14_shuffle')
    exec(sh[sh.index('def shuffled_logits'):sh.index('SHUF_SEEDS =')], ns)
    rng = np.random.default_rng(0)
    n = 3000
    kind = rng.choice([ns['KIND_REAL'], ns['KIND_FF'], ns['KIND_SBI']], n)
    y = (kind != ns['KIND_REAL']).astype(np.float32)
    t = torch.from_numpy(rng.normal(0, 3, n).astype(np.float32) + 4 * y)
    z, groups = ns['shuffled_logits'](t, y, kind, 123)
    assert len(groups) == 3 and sum(len(g) for g in groups) == n
    for g in groups:
        assert torch.equal(torch.sort(z[g]).values, torch.sort(t[g]).values)
    gate = lambda v: float(ns['kd_gate'](v, torch.from_numpy(y), torch.from_numpy(kind), 'c', 0.7, 1.0).mean())
    assert gate(z) == gate(t)
    assert float((z != t).float().mean()) > 0.99
    assert np.corrcoef(z.numpy()[y == 0], t.numpy()[y == 0])[0, 1] < 0.1        # the frame-logit link is gone
    assert torch.equal(z, ns['shuffled_logits'](t, y, kind, 123)[0])             # fixed per seed
    assert not torch.equal(z, ns['shuffled_logits'](t, y, kind, 456)[0])
    t0 = t.clone(); ns['shuffled_logits'](t, y, kind, 789); assert torch.equal(t, t0)       # input untouched
    tk = {}
    a12 = cell(nbk, 'a12_teachers')
    exec(a12[a12.index('def t_key_for'):a12.index('def ta_checkpoint')], tk)
    CFG, ARMS, _ = setup_ns(nbk)
    cfg_of = lambda arm: dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
    assert tk['t_key_for'](cfg_of('SHUF-D'), 789) == 't_logit_shuf_s789'
    assert tk['t_key_for'](cfg_of('KDL-G-D'), 789) == 't_logit' and tk['t_key_for'](cfg_of('KDL-TA-D'), 789) == 't_logit_ta_s789'
    torch.manual_seed(0)
    m = 16
    s, p = torch.randn(m), nn.functional.normalize(torch.randn(m, 1024), dim=1)
    yy = torch.tensor([0., 1.] * (m // 2)); kk = torch.tensor([0, 1] * (m // 2))
    tl, tf = torch.randn(m) * 3, nn.functional.normalize(torch.randn(m, 1024), dim=1)
    L = lambda arm, y_=yy: ns['bakd_loss'](s, p, y_, tl, tf, kk, cfg_of(arm))
    assert float(L('SHUF-D')[0]) == float(L('KDL-G-D')[0]) and float(L('SHUF-D')[1]['feat']) == 0
    assert float(L('LS-D')[1]['kd']) == 0 and float(L('E0-DX')[0]) == float(L('E0-D')[0])
    print('PASS test_shuffle_and_loss')


def test_controls_patches():
    nbk = NB['controls']
    s = cell(nbk, 'setup')
    assert s.index("os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'") < s.index('import torch')
    assert 'torch.backends.cudnn.benchmark = False' in s and 'torch.backends.cudnn.benchmark = True' not in s
    assert 'torch.use_deterministic_algorithms(True, warn_only=True)' in s and 'AMP_DTYPE = torch.float16' in s
    assert "WORK = ROOT / ('work/BAKD_addendum14_dryrun' if DRY_RUN else 'work/BAKD_addendum14')" in s
    assert "A12_WORK = ROOT / 'work/BAKD_addendum12'" in s and "MODE = 'addendum14'" in s
    assert "MODE = 'addendum14_dryrun'" in cell(DRY['controls'], 'setup')
    assert "src = A12_WORK/'eval'/FROZEN_CODE_SIG" in cell(nbk, 'seed_eval')
    assert "base = pd.read_csv(A12_WORK/'heldout'" in cell(nbk, 'heldout_add')
    ids = code_ids(nbk)
    assert ids.index('student') + 1 == ids.index('a12_teachers') == ids.index('a14_shuffle') - 1 < ids.index('preflight') < ids.index('run')
    pf = cell(nbk, 'preflight')
    for t in ("'T4' in ENV['gpu']", 'not bitwise reproducible', 'addendum 12 is not finished', 'gate coverage changed',
              'shuffling changed a group multiset', 'lacks E0-D/KD-D/KDL-G-D columns', 'already holds addendum-14 columns',
              "tl, tf = TRAIN[t_key_for(cfg, 123)][_idx]"):
        assert t in pf, t
    st = cell(nbk, 'stats_add')
    for t in ('ADDENDUM14_STATS', "'--part', 'controls'", 'results_addendum14', 'cross_notebook_s123', 'shuffled_teacher=SHUF_DIAG',
              'ADDENDUM 14 (controls) COMPLETE', "a12_run('E0-D', 123)"):
        assert t in st, t
    assert "--extra-heldout-dir" not in st and "or arm in ADD_ARMS else ('best',)" in cell(nbk, 'eval')
    assert cell(nbk, 'cost').startswith('COST = {}') and "EXPERIMENT = 'BAKD-addendum14'" in cell(nbk, 'mlflow')
    # the training path equals addendum 12's, except for the teacher key of the shuffled teacher
    for n in ('core', 'data', 'student'):
        assert cell(nbk, n) == cell(A12, n), n
    assert cell(nbk, 'a12_teachers') == cell(A12, 'a12_teachers').replace(
        "    return f'{k}_s{seed}' if k == 't_logit_ta' else k\n",
        "    return f'{k}_s{seed}' if k in ('t_logit_ta', 't_logit_shuf') else k      # addendum 14: shuffled teacher\n")
    print('PASS test_controls_patches')


def test_session():
    nbk = NB['session']
    _, ARMS, plan = setup_ns(nbk)
    assert ARMS['E0-N'] == ARMS['E0'] == dict(sbi=False, kd=False, gate='none') and ARMS['KD-N'] == ARMS['KD']
    assert plan['RUNS'] == [(s, a) for s in SEEDS for a in ('E0-N', 'KD-N')], plan['RUNS']
    _, _, dplan = setup_ns(DRY['session'], dry=True)
    assert dplan['RUNS'] == [(s, a) for s in (123, 456) for a in ('E0-N', 'KD-N')]
    s = cell(nbk, 'setup')
    assert 'torch.backends.cudnn.benchmark = True' in s and 'CUBLAS_WORKSPACE_CONFIG' not in s and 'use_deterministic' not in s
    assert "work/BAKD_addendum14_session'" in s and "MODE = 'addendum14_session'" in s
    assert "src = EVAL_WORK/'eval'/FROZEN_CODE_SIG" in cell(nbk, 'seed_eval')
    st = cell(nbk, 'stats_add')
    assert "'--part', 'session'" in st and 'results_addendum14_session' in st and 'cost=COST' not in st
    assert 'cost' not in code_ids(nbk) and "or arm in ADD_ARMS else ('best',)" in cell(nbk, 'eval')
    a7 = json.loads((HERE.parent/'BAKD_addendum7/MobileNetV4_addendum7.ipynb').read_text(encoding='utf-8'))
    for n in ('core', 'data', 'student'):
        assert cell(nbk, n) == cell(a7, n), n                # the same training code as session S6
    print('PASS test_session')


def test_stress():
    nbk = NB['stress']
    assert code_ids(nbk) == ['setup', 'utils', 'core', 'student', 'stress_setup', 'stress_score', 'stress_stats']
    s = cell(nbk, 'setup')
    assert "work/BAKD_addendum14_stress'" in s and 'STRESS_STATS = ' in s and 'STRESS_CELLS_SHA' in s
    assert "MODE = 'addendum14_stress_dryrun'" in cell(DRY['stress'], 'setup')
    ss = cell(nbk, 'stress_setup')
    ns = dict(np=np, pd=pd, Image=Image, ImageFilter=ImageFilter, io=__import__('io'), json=json)
    u = cell(nbk, 'utils')
    ns['hashlib'] = __import__('hashlib')
    exec(u[u.index('def digest'):u.index('def file_hash')], ns)
    exec(ss[ss.index('CONDITIONS = {'):ss.index('CLEAN_TOL')], ns)
    ns['FRAMES_PER_VIDEO'] = 8
    exec(ss[ss.index('def pick_frames'):ss.index('# ---- pre-flight')], ns)
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, (224, 224, 3), dtype=np.uint8)
    out = {c: ns['perturb'](arr, c, 'v/f1.png') for c in ns['CONDITIONS']}
    assert out['clean'] is arr and all(o.shape == (224, 224, 3) and o.dtype == np.uint8 for o in out.values())
    assert all(not np.array_equal(o, arr) for c, o in out.items() if c != 'clean')
    assert np.array_equal(out['noise10'], ns['perturb'](arr, 'noise10', 'v/f1.png'))          # fixed per frame
    assert not np.array_equal(out['noise10'], ns['perturb'](arr, 'noise10', 'v/f2.png'))
    assert abs(float((out['noise20'].astype(float) - arr).std()) - 20) < 1.5
    assert np.array_equal(out['blur2'], np.asarray(Image.fromarray(arr).filter(ImageFilter.GaussianBlur(radius=2))))
    d = np.abs(out['jpeg50'].astype(int) - arr).mean(), np.abs(out['jpeg90'].astype(int) - arr).mean()
    assert d[0] > d[1]
    assert np.abs(out['down4'].astype(int) - arr).mean() > np.abs(out['down2'].astype(int) - arr).mean()
    fl = pd.DataFrame(dict(member=[f'v0/{k:02d}.png' for k in range(32)] + [f'v1/{k:02d}.png' for k in range(5)],
                           video=['v0'] * 32 + ['v1'] * 5))
    keep = ns['pick_frames'](fl)
    v0 = sorted(m for m in keep if m.startswith('v0'))
    assert v0 == [f'v0/{k:02d}.png' for k in (0, 4, 9, 13, 18, 22, 27, 31)] and len([m for m in keep if m.startswith('v1')]) == 5
    sc = cell(nbk, 'stress_score')
    for t in ('CLEAN_TOL', "release_zip(ds)", "Image.BILINEAR", "STRESS_DIR/'parts'", 'gpu_view(', 'AMP_DTYPE'):
        assert t in sc or t in ss, t
    for t in ("glob(f'{arm}_s{seed}_*')", "info.get('arm') != arm", "'T4' in ENV['gpu']", "SOURCES[arm]/'eval'/FROZEN_CODE_SIG"):
        assert t in ss, t
    for t in ('train_arm(', 'TRAINED =', 'mlflow.start_run'):
        assert t not in ''.join(cell(nbk, n) for n in ('stress_setup', 'stress_score', 'stress_stats')), t
    print('PASS test_stress')


def synth(path, cols, effects, sets, rng, nv=60, frames=3, extra=None):
    path.mkdir(exist_ok=True)
    for ds in sets:
        lab = np.repeat([0, 1], nv // 2)
        rows = pd.DataFrame(dict(member=[f'{ds}/{v}/{k}.png' for v in range(nv) for k in range(frames)],
                                 video=[f'{ds}/{v}' for v in range(nv) for _ in range(frames)], label=np.repeat(lab, frames)))
        for c in cols:
            rows[c] = 1 / (1 + np.exp(-(rng.normal(size=len(rows)) + effects[c.split('#')[0]] * rows.label)))
        if extra:
            extra(ds, rows)
        rows.to_csv(path/f'{ds}.csv.gz', index=False)


def vauc(path, ds, col):
    f = pd.read_csv(path/f'{ds}.csv.gz')
    v = f.groupby(['video', 'label'], as_index=False)[col].mean()
    return 100 * roc_auc_score(v.label, v[col])


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum14_stats as st
    import addendum14_stress_stats as ss
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        # part A
        eff = {'E0-D': 0.2, 'KD-D': 0.7, 'KDL-G-D': 0.6, 'SHUF-D': 0.5, 'LS-D': 0.3, 'E0-DX': 0.2}
        cols = [f'{a}#s{s}@{w}' for a in eff if a != 'E0-DX' for s in SEEDS for w in ('best', 'final')]
        def rep_col(ds, rows):
            rows['E0-DX#s123@best'] = rows['E0-D#s123@best']; rows['E0-DX#s123@final'] = rows['E0-D#s123@final']
        synth(t/'pa', cols, eff, st.SETS, rng, extra=rep_col)
        synth(t/'ha', [c for c in cols if c.endswith('@best')], eff, st.COHORTS, rng)
        st.main(['--part', 'controls', '--pred-dir', str(t/'pa'), '--heldout-dir', str(t/'ha'), '--out', str(t/'oa')])
        R = json.loads((t/'oa'/'addendum14_controls_results.json').read_text(encoding='utf-8'))
        o2 = lambda a, s, w='best': np.mean([vauc(t/'pa', ds, f'{a}#s{s}@{w}') for ds in st.OOD2])
        o3 = lambda a, s, w='best': np.mean([vauc(t/'pa', ds, f'{a}#s{s}@{w}') for ds in st.OOD3])
        p = R['primary']['KDL-G-D - SHUF-D (ood2)']
        assert p['seeds'] == list(SEEDS) and abs(p['per_seed'][2] - (o2('KDL-G-D', 789) - o2('SHUF-D', 789))) < 1e-9
        q = R['primary']['KD-D - E0-D (ood2)']
        assert abs(q['per_seed'][0] - (o2('KD-D', 123) - o2('E0-D', 123))) < 1e-9
        r = R['secondary']['LS-D - E0-D (ood3)']
        assert abs(r['per_seed'][3] - (o3('LS-D', 2026) - o3('E0-D', 2026))) < 1e-9
        f = R['final_epoch']['KDL-G-D - LS-D (ood2)']
        assert abs(f['per_seed'][1] - (o2('KDL-G-D', 456, 'final') - o2('LS-D', 456, 'final'))) < 1e-9
        assert set(R['primary_readings']) == {'KDL-G-D - SHUF-D (ood2)', 'KDL-G-D - LS-D (ood2)', 'KD-D - E0-D (ood2)'}
        assert R['replicate']['best']['identical'] and R['replicate']['final']['max_abs_diff'] == 0
        c = R['cohorts']['WildDF']
        hv = lambda col: vauc(t/'ha', 'WildDF', col)
        assert abs(c['auroc']['KDL-G-D - SHUF-D']['per_seed'][0] - (hv('KDL-G-D#s123@best') - hv('SHUF-D#s123@best'))) < 1e-9
        assert 'reading' not in c['tpr@0.01']['contrasts']['KDL-G-D - SHUF-D'] and c['n_real'] == 30
        assert (t/'oa'/'addendum14_controls_tables.md').is_file()
        # part B
        effb = {'E0': 0.0, 'KD': 0.6, 'E0-N': 0.1, 'KD-N': 0.5}
        colsb = [f'{a}#s{s}@best' for a in effb for s in SEEDS] + [f'{a}#s{s}@final' for a in ('E0-N', 'KD-N') for s in SEEDS]
        synth(t/'pb', colsb, effb, st.SETS, rng)
        st.main(['--part', 'session', '--pred-dir', str(t/'pb'), '--out', str(t/'ob')])
        R = json.loads((t/'ob'/'addendum14_session_results.json').read_text(encoding='utf-8'))
        ob3 = lambda a, s: np.mean([vauc(t/'pb', ds, f'{a}#s{s}@best') for ds in st.OOD3])
        p = R['primary']['KD-N - E0-N (ood3)']
        assert abs(p['per_seed'][1] - (ob3('KD-N', 456) - ob3('E0-N', 456))) < 1e-9 and 'reading' in p
        d = R['session_drift']['E0-N - E0 (ood3)']
        assert abs(d['per_seed'][2] - (ob3('E0-N', 789) - ob3('E0', 789))) < 1e-9
        assert 'cohorts' not in R and 'replicate' not in R
        # part C
        effc = {a: 0.3 + 0.1 * i for i, a in enumerate(ss.ARMS)}
        colsc = [f'{a}#s{s}@best|{c}' for a in ss.ARMS for s in SEEDS for c in ss.CONDITIONS]
        synth(t/'pc', colsc, {**effc}, ss.OOD3, rng, frames=8)
        ss.main(['--stress-dir', str(t/'pc'), '--out', str(t/'oc')])
        R = json.loads((t/'oc'/'addendum14_stress_results.json').read_text(encoding='utf-8'))
        oc3 = lambda a, s, c: np.mean([vauc(t/'pc', ds, f'{a}#s{s}@best|{c}') for ds in ss.OOD3])
        k = R['contrasts_ood3']['jpeg50']['KD - E0']
        assert abs(k['per_seed'][0] - (oc3('KD', 123, 'jpeg50') - oc3('E0', 123, 'jpeg50'))) < 1e-9 and 'reading' in k
        assert 'reading' not in R['contrasts_ood3']['blur2']['MNV3-KD - MNV3']
        a = R['auroc']['ood3']['noise20']['EffB0']
        assert abs(a['mean'] - np.mean([oc3('EffB0', s, 'noise20') for s in SEEDS])) < 1e-9
        assert abs(a['drop_from_clean'] - np.mean([oc3('EffB0', s, 'clean') - oc3('EffB0', s, 'noise20') for s in SEEDS])) < 1e-9
        assert R['conditions'] == ss.CONDITIONS and (t/'oc'/'addendum14_stress_tables.md').is_file()
    print('PASS test_stats')



def test_stress_dev1():
    """Deviation 1: same notebook as part C except the tolerance (0.02), the recorded difference summary and the note hash."""
    import hashlib
    dev = load('MobileNetV4_addendum14_stress_dev1.ipynb'); base = NB['stress']
    assert code_ids(dev) == code_ids(base)
    for n in ('setup', 'utils', 'core', 'student'):
        assert cell(dev, n) == cell(base, n), n
    ss, sc, st = (cell(dev, n) for n in ('stress_setup', 'stress_score', 'stress_stats'))
    assert 'CLEAN_TOL = 0.02' in ss and 'CLEAN_TOL = 0.01' not in ss and 'CLEAN_TOL = 0.01' in cell(base, 'stress_setup')
    note = Path(__file__).resolve().parents[2]/'input/ideas/lightweight-negative-analysis-addendum-14-deviation-1.md'
    if not note.is_file():                                 # release layout
        note = note.parents[2]/'preregistration'/note.name
    assert hashlib.sha256(note.read_bytes()).hexdigest() in ss
    assert "check_detail[n] = dict(max=" in sc and 'deviation=DEVIATION' in sc and 'deviation=DEVIATION' in st
    import difflib
    allowed = ('CLEAN_TOL', 'DEVIATION', 'check', 'clean_abs_diff', 'note', 'd_ = ', 'stress_cells_sha=STRESS_CELLS_SHA')
    for n in ('stress_setup', 'stress_score', 'stress_stats'):
        changed = [l[2:] for l in difflib.ndiff(cell(base, n).splitlines(), cell(dev, n).splitlines()) if l[:2] in ('- ', '+ ')]
        assert changed and all(any(a in l for a in allowed) for l in changed), (n, changed)
    print('PASS test_stress_dev1')

if __name__ == '__main__':
    test_controls_plan()
    test_shuffle_and_loss()
    test_controls_patches()
    test_session()
    test_stress()
    test_stress_dev1()
    test_stats()
