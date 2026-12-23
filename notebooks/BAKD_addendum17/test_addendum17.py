"""CPU tests of addendum 17 (no Drive, no GPU).
  1. part A: E0-O/KD-O are the registered recipes, trained arm first; the training cells equal Addendum 14 part B's;
     base predictions from Addendum 14 part B; outputs
  2. part B: E0-F/KD-F = E0/KD plus the FP32 flag on seed 123; train_arm and the pre-flight mini-train differ from
     Addendum 12 only by the FP32 switch; an FP32 arm trains without autocast and without the grad scaler
  3. part C: probe head chosen by FF++ val video AUROC, ties to the smaller C; the evaluation path equals the cache path;
     the encoder loads from a file with a strict key match; patches of eval, held-out, stats and cost
  4. addendum17_stats.py on synthetic predictions against an independent computation
Run: python work/BAKD_addendum17/test_addendum17.py"""
import json, sys, tempfile, difflib
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F, timm
from sklearn.metrics import roc_auc_score

sys.stdout.reconfigure(encoding='utf-8')
HERE = Path(__file__).resolve().parent
SEEDS = (123, 456, 789, 2026)
load = lambda f: json.loads(Path(f).read_text(encoding='utf-8'))
NO, NOD = load(HERE/'MobileNetV4_addendum17_order.ipynb'), load(HERE/'MobileNetV4_addendum17_order_dryrun.ipynb')
NF, NFD = load(HERE/'MobileNetV4_addendum17_fp32_mclip.ipynb'), load(HERE/'MobileNetV4_addendum17_fp32_mclip_dryrun.ipynb')
A14B = load(HERE.parent/'BAKD_addendum14/MobileNetV4_addendum14_session.ipynb')
A12 = load(HERE.parent/'BAKD_addendum12/MobileNetV4_addendum12.ipynb')


def cell(nbk, n):
    return ''.join(next(c for c in nbk['cells'] if c['id'].endswith('-' + n) and c['cell_type'] == 'code')['source'])


def code_ids(nbk):
    return [c['id'].split('-', 3)[-1] for c in nbk['cells'] if c['cell_type'] == 'code']


def setup_ns(nbk, dry=False):
    s = cell(nbk, 'setup')
    g = {}
    i, j = s.index('CFG = dict('), s.index('TCFG = dict(')
    exec(f'DRY_RUN = {dry}\nSMOKE = {dry}\nARMS_TO_RUN = None\n' + s[i:j].replace('ARMS = {k: ARMS[k] for k in ARMS_TO_RUN}', ''), g)
    plan = dict(ROOT=Path('/root'))
    a, b = s.index('ADD_ARMS = ['), s.index('ARMS_TO_RUN = list(')
    exec(s[a:b].replace('if DRY_RUN:', f'if {dry}:'), plan)
    return g['ARMS'], plan


def changed(a, b):
    return [l[2:] for l in difflib.ndiff(a.splitlines(), b.splitlines()) if l[:2] in ('- ', '+ ')]


E0, KD = dict(sbi=False, kd=False, gate='none'), dict(sbi=False, kd=True, gate='c')


def test_order():
    ARMS, plan = setup_ns(NO)
    assert ARMS['E0-O'] == ARMS['E0'] == E0 and ARMS['KD-O'] == ARMS['KD'] == KD
    assert plan['RUNS'] == [(s, 'E0-O') for s in SEEDS] + [(s, 'KD-O') for s in SEEDS], plan['RUNS']
    _, dplan = setup_ns(NOD, True)
    assert dplan['RUNS'] == [(123, 'E0-O'), (456, 'E0-O'), (123, 'KD-O'), (456, 'KD-O')]
    for n in ('core', 'data', 'student', 'teacher', 'run', 'eval'):
        assert cell(NO, n).replace('E0-O', 'E0-N').replace('KD-O', 'KD-N') == cell(A14B, n) or n in ('run', 'eval'), n
    assert code_ids(NO) == code_ids(A14B)
    s = cell(NO, 'setup')
    assert "WORK = ROOT / ('work/BAKD_addendum17_order_dryrun' if DRY_RUN else 'work/BAKD_addendum17_order')" in s
    assert "A14S_WORK = ROOT / 'work/BAKD_addendum14_session'" in s and "MODE = 'addendum17_order'" in s
    assert 'torch.backends.cudnn.benchmark = True' in s and 'use_deterministic_algorithms' not in s   # standard session
    assert "src = A14S_WORK/'eval'/FROZEN_CODE_SIG" in cell(NO, 'seed_eval')
    assert "base = pd.read_csv(A14S_WORK/'heldout'" in cell(NO, 'heldout_add')
    pf = cell(NO, 'preflight')
    for t in ("ARMS['E0-O'] == ARMS_BASE['E0']", 'training order is not arm first', 'lacks E0-N/KD-N columns',
              'Addendum 14 part B is not finished', 'already holds addendum-17 columns'):
        assert t in pf, t
    st = cell(NO, 'stats_add')
    for t in ('ADDENDUM17_STATS', "results_addendum17_order", "'--part', 'order'", 'ADDENDUM 17 (order) COMPLETE'):
        assert t in st, t
    assert "or arm in ADD_ARMS else ('best',)" in cell(NO, 'eval')
    print('PASS test_order')


def test_fp32():
    ARMS, plan = setup_ns(NF)
    assert ARMS['E0-F'] == dict(E0, fp32=True) and ARMS['KD-F'] == dict(KD, fp32=True)
    assert plan['RUNS'] == [(123, 'E0-F'), (123, 'KD-F')], plan['RUNS']
    _, dplan = setup_ns(NFD, True)
    assert set(dplan['RUNS']) == {(123, 'E0'), (123, 'KD'), (123, 'E0-F'), (123, 'KD-F'), (456, 'E0'), (456, 'KD')}
    s = cell(NF, 'setup')
    assert 'torch.use_deterministic_algorithms(True, warn_only=True)' in s and 'AMP_DTYPE = torch.float16' in s
    assert "WORK = ROOT / ('work/BAKD_addendum17_dryrun' if DRY_RUN else 'work/BAKD_addendum17')" in s
    assert "A12_WORK = ROOT / 'work/BAKD_addendum12'" in s and 'S6_HELDOUT' not in s
    for n in ('core', 'data', 'a12_teachers'):
        assert cell(NF, n) == cell(A12, n), n
    ch = changed(cell(A12, 'student'), cell(NF, 'student'))
    assert ch and all(('_amp' in l) or ('scaler = torch.amp.GradScaler' in l) or ("torch.autocast('cuda', dtype=AMP_DTYPE" in l)
                      for l in ch), ch
    ch = changed(cell(A12, 'preflight'), cell(NF, 'preflight'))
    assert any('enabled=_amp != torch.float32' in l for l in ch)
    # an FP32 arm trains without autocast and grad scaler: execute the switch as written in train_arm
    src = cell(NF, 'student')
    i = src.index("    _amp = torch.float32 if cfg.get('fp32') else AMP_DTYPE")
    line = src[i:src.index('\n', i)].strip()
    for cfg, amp in ((dict(fp32=True), torch.float32), ({}, torch.float16)):
        g = dict(cfg=cfg, AMP_DTYPE=torch.float16, torch=torch); exec(line, g)
        assert g['_amp'] == amp
    assert "with torch.autocast('cuda', dtype=AMP_DTYPE, enabled=_amp != torch.float32):" in src
    assert "scaler = torch.amp.GradScaler('cuda', enabled=_amp == torch.float16)" in src
    pf = cell(NF, 'preflight')
    for t in ("dict(ARMS_BASE['E0'], fp32=True)", "dict(ARMS_BASE['KD'], fp32=True)", 'addendum 12 is not finished',
              'lacks E0-D/KD-D columns', 'already holds addendum-17 columns', 'PROBE_VAL_FLOOR', 'does not reproduce the cached logits'):
        assert t in pf, t
    print('PASS test_fp32')


def probe_ns():
    ns = dict(torch=torch, nn=nn, F=F, np=np, pd=pd, timm=timm, Path=Path, DEVICE='cpu')
    exec(cell(NF, 'core'), ns)
    src = cell(NF, 'a17_probe')
    exec(src[:src.index('_psig = digest(')], ns)
    return ns


def test_probe():
    ns = probe_ns()
    assert ns['MCLIP']['revision'] == '7628ba98854d84a318027e036c582df9841c556b' and ns['MCLIP']['size'] == 256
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
    h = ns['fit_probe_head'](Xtr[tr], mtr.label.to_numpy()[tr], Xva, mva)

    def vauc(C):
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(C=C, class_weight='balanced', solver='lbfgs', max_iter=5000).fit(Xtr[tr], mtr.label.to_numpy()[tr])
        p = 1 / (1 + np.exp(-clf.decision_function(Xva)))
        v = mva.assign(p=p).groupby(['video', 'label', 'kind'], as_index=False).p.mean()
        v = v[v.kind != KS]
        return roc_auc_score(v.label, v.p), clf
    aucs = {C: vauc(C)[0] for C in ns['PROBE_C_GRID']}
    best = max(aucs.values())
    assert h['C'] == min(C for C, a in aucs.items() if a == best), (h['C'], aucs)
    _, clf = vauc(h['C'])
    assert np.allclose(ns['head_logit'](Xva, h), clf.decision_function(Xva), atol=1e-4)
    _f = ns['ff_val_video_auc']; ns['ff_val_video_auc'] = lambda meta, p: 0.8
    assert ns['fit_probe_head'](Xtr[tr], mtr.label.to_numpy()[tr], Xva, mva)['C'] == ns['PROBE_C_GRID'][0]
    ns['ff_val_video_auc'] = _f
    # the encoder loads from a file with a strict key match (here a random state dict in timm's own format)
    with tempfile.TemporaryDirectory() as t:
        enc0 = timm.create_model(ns['MCLIP']['arch'], pretrained=False)
        torch.save(enc0.state_dict(), Path(t)/'pytorch_model.bin')
        ns.update(hf_hub_download=lambda *a, **k: str(Path(t)/'pytorch_model.bin'), LOCAL=Path(t),
                  file_hash=lambda p: 'x')
        enc, w = ns['mclip_encoder']()
        assert all(torch.equal(a, b) for a, b in zip(enc0.state_dict().values(), enc.state_dict().values()))
        assert w['revision'] == ns['MCLIP']['revision']
        bad = dict(enc0.state_dict()); bad.pop(next(iter(bad)))
        torch.save(bad, Path(t)/'pytorch_model.bin')
        try:
            ns['mclip_encoder'](); raise AssertionError('a missing key was accepted')
        except RuntimeError:
            pass
    # evaluation path: ImageNet-normalised view -> MclipProbe equals the cache path (mclip_feats + head_logit)
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    ns.update(MEAN=MEAN, STD=STD, CFG=dict(teacher_batch=4), tqdm=lambda it, **k: it)
    enc.eval()
    x = torch.from_numpy(rng.integers(0, 256, (6, 3, 224, 224), dtype=np.uint8))
    feats = ns['mclip_feats'](enc, x.numpy(), 'test')
    assert feats.shape == (6, 512) and torch.allclose(feats.norm(dim=1), torch.ones(6), atol=1e-4)
    head = dict(coef=rng.normal(0, 1, (1, 512)), intercept=np.array([0.3]))
    z_cache = ns['head_logit'](feats.numpy(), head)
    view = (x.float() / 255 - MEAN) / STD
    with torch.inference_mode():
        z_eval = ns['MclipProbe'](enc, head['coef'], head['intercept'])(view).numpy()
    assert z_eval.shape == (6,) and np.allclose(z_eval, z_cache, atol=1e-3), np.abs(z_eval - z_cache).max()
    # patches
    ids = code_ids(NF)
    assert ids.index('student') + 1 == ids.index('a12_teachers') == ids.index('a17_probe') - 1 < ids.index('preflight')
    ev = cell(NF, 'eval')
    assert "ALL_MODELS['MCLIP_probe'] = probe_model()" in ev and 'col_provenance(c) if c != ' in ev
    assert "MODEL_SIZE['MCLIP_probe'] = MCLIP['size']" in ev and "MODEL_SIZE['MCLIP_probe'] = MCLIP['size']" in cell(NF, 'heldout_add')
    pc = cell(NF, 'a17_probe')     # the evaluation-path check: probe at its own size, moved outside inference mode, then dropped
    assert "_m = probe_model()  " in pc and "size=MCLIP['size'])" in pc and 'PROBE_MODEL = None' in pc
    assert pc.split('_m = probe_model()')[1].split('\n')[1].startswith('with torch.no_grad():') and 'PROBE_MODEL.cpu()' not in pc
    ho = cell(NF, 'heldout_add')
    for t in ("base = pd.read_csv(A12_WORK/'heldout'", "ho_new['MCLIP_probe'] = probe_model()",
              "if k != 'MCLIP_probe' or name in PROBE_COHORTS", 'HO_ALL.clear()'):
        assert t in ho, t
    assert "src = A12_WORK/'eval'/FROZEN_CODE_SIG" in cell(NF, 'seed_eval')
    st = cell(NF, 'stats_add')
    for t in ('ADDENDUM17_STATS', 'results_addendum17', "'--part', 'fp32'", 'cost_addendum17.json', 'probe=',
              'ADDENDUM 17 (fp32, probe) COMPLETE'):
        assert t in st, t
    assert '--extra-heldout-dir' not in st
    co = cell(NF, 'cost')
    for t in ("'MobileCLIP-S0 probe @256'", "'MNV4-S @224'", "'EfficientNet-B0 @224'", 'torch.set_num_threads(1)', 'FlopCounterMode'):
        assert t in co, t
    print('PASS test_probe')


def test_cost_cell():
    """The cost cell runs on CPU with the notebook's names (dry-run sizes)."""
    import random, time, gc
    written = {}
    g = dict(torch=torch, nn=nn, F=F, np=np, timm=timm, random=random, time=time, gc=gc, json=json, DRY_RUN=True,
             MODEL_NAME='mobilenetv4_conv_small.e2400_r224_in1k', MCLIP=dict(arch='fastvit_mci0.apple_mclip'),
             ENV=dict(torch=torch.__version__, timm=timm.__version__), WORK=Path('.'),
             atomic_json=lambda p, d: written.update(d), open=lambda *a, **k: iter(['model name : test cpu']))
    exec(cell(NF, 'cost'), g)
    c = g['COST']
    assert abs(c['MNV4-S @224']['params_M'] - 2.494) < 0.01 and abs(c['MNV4-S @224']['gmacs'] - 0.185) < 0.005
    assert 11.0 < c['MobileCLIP-S0 probe @256']['params_M'] < 11.5 and c['MobileCLIP-S0 probe @256']['size'] == 256
    assert written and all(v['cpu1t_median_ms'] > 0 for k, v in c.items() if not k.startswith('_'))
    print('PASS test_cost_cell')


def synth(tmp, rng):
    pdir, hdir = Path(tmp)/'eval', Path(tmp)/'heldout'
    pdir.mkdir(); hdir.mkdir()
    eff = {'E0': 0.0, 'KD': 0.3, 'E0-N': 0.1, 'KD-N': 0.4, 'E0-O': -0.2, 'KD-O': 0.3, 'E0-D': 0.05, 'KD-D': 0.35}
    for ds in ['FFpp_test', 'CelebDFv2', 'DFDC', 'DFDCP', 'DFD', 'WildDF']:
        nv = 60
        lab = np.repeat(np.arange(nv) % 2, 4)
        fr = pd.DataFrame(dict(member=[f'{ds}/{i}' for i in range(nv * 4)], video=np.repeat([f'v{i}' for i in range(nv)], 4), label=lab))
        base = rng.normal(0, 1, len(fr))
        for arm, e in eff.items():
            for sd in SEEDS:
                for ck in ('best', 'final'):
                    z = base + (0.6 + e + rng.normal(0, 0.05)) * lab + 0.8 * rng.normal(0, 1, len(fr))
                    fr[f'{arm}#s{sd}@{ck}'] = 1 / (1 + np.exp(-z))
        for arm in ('E0-F', 'KD-F'):
            for ck in ('best', 'final'):
                fr[f'{arm}#s123@{ck}'] = np.clip(fr[f'{arm[:2]}-D#s123@{ck}'] + rng.normal(0, 0.01, len(fr)), 0, 1)
        fr['MCLIP_probe'] = 1 / (1 + np.exp(-(base + 0.9 * lab + rng.normal(0, 1, len(fr)))))
        fr.to_csv((hdir if ds in ('DFD', 'WildDF') else pdir)/f'{ds}.csv.gz', index=False)
    return pdir, hdir


def test_stats():
    sys.path.insert(0, str(HERE))
    import addendum17_stats as S
    from scipy import stats as st
    rng = np.random.default_rng(3)
    with tempfile.TemporaryDirectory() as t:
        pdir, hdir = synth(t, rng)
        frames = {ds: pd.read_csv(pdir/f'{ds}.csv.gz') for ds in S.SETS}

        def vauc(ds, col, fr=None):
            fr = frames[ds] if fr is None else fr
            v = fr.groupby(['video', 'label'], as_index=False)[col].mean()
            return 100 * roc_auc_score(v.label, v[col])
        ood3 = lambda col: np.mean([vauc(ds, col) for ds in S.OOD3])
        # part A, primary: E0-O - E0-N on 3-OOD, paired by seed, 90 % t-interval
        S.main(['--part', 'order', '--pred-dir', str(pdir), '--heldout-dir', str(hdir), '--out', str(Path(t)/'oa')])
        R = json.loads((Path(t)/'oa'/'addendum17_order_results.json').read_text(encoding='utf-8'))
        d = np.array([ood3(f'E0-O#s{s}@best') - ood3(f'E0-N#s{s}@best') for s in SEEDS])
        h = st.t.ppf(0.95, 3) * d.std(ddof=1) / 2
        p = R['primary']['E0-O - E0-N (ood3)']
        assert np.isclose(p['mean'], d.mean()) and np.allclose(p['ci90'], [d.mean() - h, d.mean() + h])
        assert R['primary_reading'] == ('excludes zero' if (d.mean() - h > 0 or d.mean() + h < 0) else 'includes zero')
        assert 'reading' not in p and 'reading' in R['secondary']['KD-O - E0-O (ood3)'] and 'reading' not in R['secondary']['KD-O - KD-N (ood3)']
        assert set(R['cohorts']) == {'DFD', 'WildDF'} and (Path(t)/'oa'/'addendum17_order_tables.md').is_file()
        # parts B and C
        (Path(t)/'cost.json').write_text(json.dumps({'MNV4-S @224': dict(params_M=2.49)}), encoding='utf-8')
        S.main(['--part', 'fp32', '--pred-dir', str(pdir), '--heldout-dir', str(hdir), '--cost', str(Path(t)/'cost.json'),
                '--out', str(Path(t)/'of')])
        R = json.loads((Path(t)/'of'/'addendum17_fp32_results.json').read_text(encoding='utf-8'))
        r = R['fp32']['best']['ood3']
        assert np.isclose(r['E0-F - E0-D (s123)'], ood3('E0-F#s123@best') - ood3('E0-D#s123@best'))
        assert np.isclose(r['KD-F - E0-F (s123)'], ood3('KD-F#s123@best') - ood3('E0-F#s123@best'))
        mx = max(np.abs(frames[ds]['E0-F#s123@best'] - frames[ds]['E0-D#s123@best']).max() for ds in S.SETS)
        assert np.isclose(R['fp32_vs_fp16_frames']['best']['max_abs_diff'], mx)
        pr = R['probe']['ood3']
        assert np.isclose(pr['probe'], ood3('MCLIP_probe'))
        refs = [ood3(f'KD-D#s{s}@best') for s in SEEDS]
        assert np.isclose(pr['refs']['KD-D']['mean'], np.mean(refs)) and np.isclose(pr['refs']['KD-D']['min'], min(refs))
        assert pr['probe_vs_range']['KD-D'] == ('below' if pr['probe'] < min(refs) else 'above' if pr['probe'] > max(refs) else 'inside')
        dfd = pd.read_csv(hdir/'DFD.csv.gz')
        assert np.isclose(R['cohorts']['DFD']['auroc']['MCLIP_probe']['mean'], vauc('DFD', 'MCLIP_probe', dfd))
        assert R['cost'] == {'MNV4-S @224': dict(params_M=2.49)}
        assert (Path(t)/'of'/'addendum17_fp32_tables.md').read_text(encoding='utf-8').count('|') > 20
    print('PASS test_stats')


if __name__ == '__main__':
    test_order()
    test_fp32()
    test_probe()
    test_cost_cell()
    test_stats()
    print('ALL ADDENDUM-17 TESTS PASSED')
