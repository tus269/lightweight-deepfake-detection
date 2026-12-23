"""CPU tests of addendum 16 (no Drive, no GPU).
  1. arm table and run plan (E0-DY = E0 on seed 123 first; KDL-FF = KDL-G-D with the FF-T key; SHUF-FF = KDL-FF shuffled)
  2. the shuffle rule is SHUF-D's; the seed-matched key; KDL-FF and SHUF-FF reproduce the KDL-G-D loss given one logit
  3. FF-T head: C chosen by FF++ val video AUROC (SBI videos excluded), ties to the smaller C, logits = decision values;
     the evaluation path (ImageNet view -> CLIP view) equals the cache path on the same frames
  4. the patches: deterministic settings, addendum-12 sources read only, FF-T on the development sets and DFD/WildDF only,
     cross-notebook replicate, outputs; the training cells equal addendum 12's except the teacher cells
  5. addendum16_stats.py on synthetic predictions against an independent computation, and its reading rule
Run: python work/BAKD_addendum16/test_addendum16.py"""
import json, sys, tempfile, types
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
SEEDS = (123, 456, 789, 2026)
load = lambda f: json.loads(Path(f).read_text(encoding='utf-8'))
NB = load(HERE/'MobileNetV4_addendum16.ipynb')
DRY = load(HERE/'MobileNetV4_addendum16_dryrun.ipynb')
A12 = load(HERE.parent/'BAKD_addendum12/MobileNetV4_addendum12.ipynb')
A14 = load(HERE.parent/'BAKD_addendum14/MobileNetV4_addendum14_controls.ipynb')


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


def teacher_ns():
    """The FF-T helper functions of the a16_teacher cell, with the notebook's core and CPU stand-ins."""
    ns = dict(torch=torch, nn=nn, F=F, np=np, pd=pd, timm=timm, Path=Path, DEVICE='cpu')
    exec(cell(NB, 'core'), ns)
    src = cell(NB, 'a16_teacher')
    exec(src[:src.index('_fsig = digest(')], ns)
    exec(src[src.index('def shuffled_logits'):src.index('SHUF_SEEDS =')], ns)
    return ns


def test_plan():
    CFG, ARMS, plan = setup_ns(NB)
    E0, KD = dict(sbi=False, kd=False, gate='none'), dict(sbi=False, kd=True, gate='c')
    assert ARMS['E0-DY'] == ARMS['E0'] == ARMS['E0-D'] == E0
    assert ARMS['KDL-G-D'] == dict(KD, loss=dict(beta=0.0))
    assert ARMS['KDL-FF'] == dict(ARMS['KDL-G-D'], t_key='t_logit_ff')
    assert ARMS['SHUF-FF'] == dict(ARMS['KDL-G-D'], t_key='t_logit_ffshuf')
    assert CFG['loss'] == dict(T=2.0, alpha=1.0, beta=0.5, tau=0.7, lam_sbi=0.25)
    assert plan['RUN_PLAN'] == {123: ['E0-DY', 'KDL-FF', 'SHUF-FF'], **{s: ['KDL-FF', 'SHUF-FF'] for s in SEEDS[1:]}}
    assert plan['RUNS'] == [(123, 'E0-DY')] + [(s, 'KDL-FF') for s in SEEDS] + [(s, 'SHUF-FF') for s in SEEDS], plan['RUNS']
    _, _, dplan = setup_ns(DRY, dry=True)
    assert dplan['RUN_PLAN'] == {123: ['E0', 'KD', 'E0-DY', 'KDL-FF', 'SHUF-FF'], 456: ['E0', 'KD', 'KDL-FF', 'SHUF-FF']}
    print('PASS test_plan')


def test_shuffle_and_loss():
    ns = teacher_ns()
    a14 = cell(A14, 'a14_shuffle')
    src = cell(NB, 'a16_teacher')
    assert src[src.index('def shuffled_logits'):src.index('SHUF_SEEDS =')].strip() == a14[a14.index('def shuffled_logits'):a14.index('SHUF_SEEDS =')].strip()
    rng = np.random.default_rng(0)
    n = 2000
    kind = rng.choice([ns['KIND_REAL'], ns['KIND_FF'], ns['KIND_SBI']], n)
    y = (kind != ns['KIND_REAL']).astype(np.float32)
    t = torch.from_numpy(rng.normal(0, 3, n).astype(np.float32) + 4 * y)
    z, groups = ns['shuffled_logits'](t, y, kind, 123)
    for g in groups:
        assert torch.equal(torch.sort(z[g]).values, torch.sort(t[g]).values)
    assert torch.equal(z, ns['shuffled_logits'](t, y, kind, 123)[0]) and float((z != t).float().mean()) > 0.99
    tk = {}
    a12 = cell(NB, 'a12_teachers')
    exec(a12[a12.index('def t_key_for'):a12.index('def ta_checkpoint')], tk)
    CFG, ARMS, _ = setup_ns(NB)
    cfg_of = lambda arm: dict(ARMS[arm], **{**CFG['loss'], **ARMS[arm].get('loss', {})})
    assert tk['t_key_for'](cfg_of('KDL-FF'), 789) == 't_logit_ff'
    assert tk['t_key_for'](cfg_of('SHUF-FF'), 789) == 't_logit_ffshuf_s789'
    assert tk['t_key_for'](cfg_of('KDL-G-D'), 789) == 't_logit' and tk['t_key_for'](cfg_of('KDL-TA-D'), 789) == 't_logit_ta_s789'
    torch.manual_seed(0)
    m = 16
    s, p = torch.randn(m), F.normalize(torch.randn(m, 1024), dim=1)
    yy = torch.tensor([0., 1.] * (m // 2)); kk = torch.tensor([0, 1] * (m // 2))
    tl, tf = torch.randn(m) * 3, F.normalize(torch.randn(m, 1024), dim=1)
    L = lambda arm: ns['bakd_loss'](s, p, yy, tl, tf, kk, cfg_of(arm))
    assert float(L('KDL-FF')[0]) == float(L('SHUF-FF')[0]) == float(L('KDL-G-D')[0]) and float(L('KDL-FF')[1]['feat']) == 0
    assert float(L('KDL-FF')[1]['kd']) != 0 and float(L('E0-DY')[0]) == float(L('E0-D')[0])
    print('PASS test_shuffle_and_loss')


def test_fft_head_and_eval_path():
    ns = teacher_ns()
    KR, KF, KS = ns['KIND_REAL'], ns['KIND_FF'], ns['KIND_SBI']
    rng = np.random.default_rng(1)
    d = 16

    def split(nv, sep):
        rows, X = [], []
        for v in range(nv):
            k = [KR, KF, KS][v % 3]; lab = int(k != KR); mu = rng.normal(0, 1, d) * 0.1 + sep * lab
            for _ in range(8):
                rows.append(dict(video=f'v{v}', label=lab, kind=k)); X.append(mu + rng.normal(0, 1, d))
        return pd.DataFrame(rows), np.asarray(X)
    mtr, Xtr = split(150, 0.6)
    mva, Xva = split(60, 0.6)
    tr = mtr.kind.to_numpy() != KS
    h = ns['fit_fft_head'](Xtr[tr], mtr.label.to_numpy()[tr], Xva, mva)
    # independent: video AUROC on FF++ val videos only (real + FF), mean frame probability
    def vauc(C):
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=C, class_weight='balanced', solver='lbfgs', max_iter=5000).fit(Xtr[tr], mtr.label.to_numpy()[tr])
        p = 1 / (1 + np.exp(-clf.decision_function(Xva)))
        v = mva.assign(p=p).groupby(['video', 'label', 'kind'], as_index=False).p.mean()
        v = v[v.kind != KS]
        return roc_auc_score(v.label, v.p), clf
    aucs = {C: vauc(C)[0] for C in ns['FFT_C_GRID']}
    best = max(aucs.values())
    assert h['C'] == min(C for C, a in aucs.items() if a == best), (h['C'], aucs)
    assert [r['C'] for r in h['grid']] == list(ns['FFT_C_GRID'])
    assert np.allclose([r['val_video_auc'] for r in h['grid']], [aucs[C] for C in ns['FFT_C_GRID']])
    _, clf = vauc(h['C'])
    assert np.allclose(ns['head_logit'](Xva, h), clf.decision_function(Xva), atol=1e-4)
    # ties go to the smaller C: the same AUROC on every C
    _f = ns['ff_val_video_auc']; ns['ff_val_video_auc'] = lambda meta, p: 0.8
    assert ns['fit_fft_head'](Xtr[tr], mtr.label.to_numpy()[tr], Xva, mva)['C'] == ns['FFT_C_GRID'][0]
    ns['ff_val_video_auc'] = _f
    # evaluation path: ImageNet-normalised view -> FFTeacher equals the cache path (clip_feats + head_logit)
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ns.update(MEAN=MEAN, STD=STD, CLIP_MEAN=torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1),
              CLIP_STD=torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1),
              CFG=dict(teacher_batch=4), tqdm=lambda it, **k: it)

    class Vis(nn.Module):                     # stand-in for the CLIP vision tower: conv + pooling -> pooler_output
        def __init__(self):
            super().__init__(); torch.manual_seed(0); self.c = nn.Conv2d(3, 8, 14, 14)
        def forward(self, pixel_values):
            return types.SimpleNamespace(pooler_output=self.c(pixel_values).mean((2, 3)))
    vis = Vis().eval()
    x = torch.from_numpy(rng.integers(0, 256, (6, 3, 224, 224), dtype=np.uint8))
    feats = ns['clip_feats'](vis, x.numpy(), 'test')
    head = dict(coef=rng.normal(0, 1, (1, 8)), intercept=np.array([0.3]))
    z_cache = ns['head_logit'](feats.numpy(), head)
    view = (x.float() / 255 - MEAN) / STD                     # gpu_view(x, False, size=224) on 224 px frames
    with torch.inference_mode():
        z_eval = ns['FFTeacher'](vis, head['coef'], head['intercept'])(view).numpy()
    assert z_eval.shape == (6,) and np.allclose(z_eval, z_cache, atol=1e-4), np.abs(z_eval - z_cache).max()
    print('PASS test_fft_head_and_eval_path')


def test_patches():
    s = cell(NB, 'setup')
    assert s.index("os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'") < s.index('import torch')
    assert 'torch.backends.cudnn.benchmark = False' in s and 'torch.backends.cudnn.benchmark = True' not in s
    assert 'torch.use_deterministic_algorithms(True, warn_only=True)' in s and 'AMP_DTYPE = torch.float16' in s
    assert "WORK = ROOT / ('work/BAKD_addendum16_dryrun' if DRY_RUN else 'work/BAKD_addendum16')" in s
    assert "A12_WORK = ROOT / 'work/BAKD_addendum12'" in s and "MODE = 'addendum16'" in s and 'S6_HELDOUT' not in s
    assert "MODE = 'addendum16_dryrun'" in cell(DRY, 'setup')
    assert "src = A12_WORK/'eval'/FROZEN_CODE_SIG" in cell(NB, 'seed_eval')
    tc = cell(NB, 'a16_teacher')   # evaluation-path check: FF-T moved outside inference mode, then dropped for a fresh copy
    assert tc.split('_m = fft_model()')[1].split('\n')[1] == 'with torch.no_grad():' and 'FFT_MODEL = None; gc.collect()' in tc
    assert 'FFT_MODEL.cpu()' not in tc
    ho = cell(NB, 'heldout_add')
    for t in ("base = pd.read_csv(A12_WORK/'heldout'", "ho_new['FFT_teacher'] = fft_model()",
              "if k != 'FFT_teacher' or name in FFT_COHORTS", 'col_provenance(c)', 'HO_ALL.clear()'):
        assert t in ho, t
    assert "FFT_COHORTS = ('DFD', 'WildDF')" in cell(NB, 'a16_teacher')
    ev = cell(NB, 'eval')
    assert "ALL_MODELS['FFT_teacher'] = fft_model()" in ev and 'col_provenance(c) if c != ' in ev
    assert "or arm in ADD_ARMS else ('best',)" in ev
    ids = code_ids(NB)
    assert ids.index('student') + 1 == ids.index('a12_teachers') == ids.index('a16_teacher') - 1 < ids.index('preflight') < ids.index('run')
    pf = cell(NB, 'preflight')
    for t in ("'T4' in ENV['gpu']", 'not bitwise reproducible', 'addendum 12 is not finished', 'gate coverage changed',
              'shuffling changed a group multiset', 'lacks E0-D/KDL-G-D columns', 'already holds addendum-16 columns',
              'does not reproduce the KDL-G-D loss', 'FFT_VAL_FLOOR', "tl, tf = TRAIN[t_key_for(cfg, 123)][_idx]"):
        assert t in pf, t
    st = cell(NB, 'stats_add')
    for t in ('ADDENDUM16_STATS', 'results_addendum16', 'cross_notebook_s123', "run_dir('E0-DY', 123)", 'teacher_fft=',
              'ADDENDUM 16 COMPLETE', "a12_run('E0-D', 123)"):
        assert t in st, t
    assert '--extra-heldout-dir' not in st and "'--part'" not in st
    assert cell(NB, 'cost').startswith('COST = {}') and "EXPERIMENT = 'BAKD-addendum16'" in cell(NB, 'mlflow')
    for n in ('core', 'data', 'student'):
        assert cell(NB, n) == cell(A12, n), n
    assert cell(NB, 'a12_teachers') == cell(A12, 'a12_teachers').replace(
        "    return f'{k}_s{seed}' if k == 't_logit_ta' else k\n",
        "    return f'{k}_s{seed}' if k in ('t_logit_ta', 't_logit_ffshuf') else k      # addendum 16: shuffled FF-T\n")
    t = cell(NB, 'a16_teacher')
    for x in ("TCFG['clip_id']", "TCFG['clip_revision']", "class_weight='balanced'", "solver='lbfgs'", 'max_iter=5000',
              'FFT_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)', 'FFT_VAL_FLOOR = 0.75', "TRAIN['kind'] != KIND_SBI"):
        assert x in t, x
    print('PASS test_patches')


def synth(tmp, rng, gain=2.0, fft_strength=1.0):
    """Synthetic frame predictions: 4 frames per video; KDL-FF better than E0-D by `gain` in logit units."""
    pdir, hdir = Path(tmp)/'eval', Path(tmp)/'heldout'
    pdir.mkdir(); hdir.mkdir()
    eff = {'E0-D': 0.0, 'E0-DY': 0.0, 'KDL-G-D': 0.4, 'KDL-FF': gain * 0.2, 'SHUF-FF': 0.1}
    for ds in ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP', 'DFD', 'WildDF']:
        nv = 60
        lab = np.repeat(np.arange(nv) % 2, 4)
        fr = pd.DataFrame(dict(member=[f'{ds}/{i}' for i in range(nv * 4)], video=np.repeat([f'v{i}' for i in range(nv)], 4), label=lab))
        base = rng.normal(0, 1, len(fr))
        for arm, e in eff.items():
            if arm == 'E0-DY':
                continue
            for sd in SEEDS:
                for ck in ('best', 'final'):
                    z = base + (0.6 + e + rng.normal(0, 0.05)) * lab + 0.8 * rng.normal(0, 1, len(fr))
                    fr[f'{arm}#s{sd}@{ck}'] = 1 / (1 + np.exp(-z))
        for ck in ('best', 'final'):
            fr[f'E0-DY#s123@{ck}'] = fr[f'E0-D#s123@{ck}']
        fr['FFT_teacher'] = 1 / (1 + np.exp(-(base + fft_strength * lab + rng.normal(0, 1, len(fr)))))
        fr['GenD_teacher'] = 1 / (1 + np.exp(-(base + 2.0 * lab)))
        fr.to_csv((hdir if ds in ('DFD', 'WildDF') else pdir)/f'{ds}.csv.gz', index=False)
    return pdir, hdir


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum16_stats as S
    rng = np.random.default_rng(5)
    with tempfile.TemporaryDirectory() as tmp:
        pdir, hdir = synth(tmp, rng)
        res = S.analyse(pdir, hdir)
        # independent: 3-OOD mean of video AUROC per seed, KDL-FF - E0-D
        def vauc(ds, c):
            fr = pd.read_csv(pdir/f'{ds}.csv.gz'); v = fr.groupby(['video', 'label'], as_index=False)[c].mean()
            return 100 * roc_auc_score(v.label, v[c])
        d = [np.mean([vauc(ds, f'KDL-FF#s{s}@best') - vauc(ds, f'E0-D#s{s}@best') for ds in S.OOD3]) for s in SEEDS]
        r = res['primary']['KDL-FF - E0-D (ood3)']
        assert np.allclose(r['per_seed'], d) and np.isclose(r['mean'], np.mean(d))
        assert res['replicate']['best']['identical'] and res['replicate']['final']['identical']
        t = res['teacher']
        assert np.isclose(t['auroc']['FFT_teacher']['DFDC'], vauc('DFDC', 'FFT_teacher'))
        assert np.isclose(t['mean_auroc']['GenD_teacher']['ood3'], np.mean([vauc(ds, 'GenD_teacher') for ds in S.OOD3]))
        assert set(t['auroc']['FFT_teacher']) == {'FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP', 'DFD', 'WildDF'}
        assert set(res['cohorts']) == {'DFD', 'WildDF'} and res['reading']['case'] in (
            'gain without benchmark-adjacent teacher', 'not separable', 'consistent with teacher selection', 'no rule applies')
        md = S.tables(res)
        assert 'Teachers (video AUROC' in md and 'Reading:' in md
    # the reading rule, case by case
    pr = lambda lo, hi, rd: dict(mean=(lo + hi) / 2, ci90=[lo, hi], reading=rd)
    base = dict(primary={'KDL-FF - E0-D (ood3)': pr(-1, 1, 'equivalent'), 'KDL-FF - E0-D (ood2)': pr(-2, 2, 'inconclusive')},
                secondary={'KDL-G-D - E0-D (ood3)': pr(0.5, 3.5, 'inconclusive')},
                teacher=dict(mean_auroc={'FFT_teacher': {'ood3': 70.0}}), mean_auroc={'ood3': {'E0-D': 75.0}})
    assert S.reading(base)['case'] == 'not separable'
    assert S.reading(dict(base, teacher=dict(mean_auroc={'FFT_teacher': {'ood3': 80.0}})))['case'] == 'consistent with teacher selection'
    up = dict(base, primary=dict(base['primary'], **{'KDL-FF - E0-D (ood2)': pr(0.2, 3.0, 'inconclusive')}))
    assert S.reading(up)['case'] == 'gain without benchmark-adjacent teacher'
    neg = dict(base, secondary={'KDL-G-D - E0-D (ood3)': pr(-3, 1, 'inconclusive')})
    assert S.reading(neg)['case'] == 'no rule applies'
    harm = dict(base, primary=dict(base['primary'], **{'KDL-FF - E0-D (ood3)': pr(-4, -2, 'harmful')}))
    assert S.reading(harm)['case'] == 'no rule applies'
    print('PASS test_stats')


if __name__ == '__main__':
    test_plan()
    test_shuffle_and_loss()
    test_fft_head_and_eval_path()
    test_patches()
    test_stats()
    print('ALL ADDENDUM-16 TESTS PASSED')
