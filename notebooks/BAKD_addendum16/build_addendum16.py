"""Build the addendum-16 notebook (input/ideas/lightweight-negative-analysis-addendum-16.md) and its dry-run twin:
  MobileNetV4_addendum16{,_dryrun}.ipynb — teacher FF-T (frozen OpenAI CLIP ViT-L/14 + a linear head fitted and selected
      on FF++ only); students E0-DY (seed 123), KDL-FF and SHUF-FF (four seeds each) in the deterministic setting of
      addendum 12 (built on build_addendum12.py: the same patches, then the addendum-16 patches below); FF-T is scored on
      the development sets and on DFD and WildDeepfake for description only. Writes work/BAKD_addendum16.
Every patch is asserted. The notebook reads work/BAKD_eval, work/BAKD_addendum and work/BAKD_addendum12 read only.
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum12', here.parent/'BAKD_addendum12/build_addendum12.py')
b12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b12)
ba = b12.ba
rep = ba.rep
spec14 = importlib.util.spec_from_file_location('build_addendum14', here.parent/'BAKD_addendum14/build_addendum14.py')
b14 = importlib.util.module_from_spec(spec14); spec14.loader.exec_module(b14)
stats16 = (here/'addendum16_stats.py').read_text(encoding='utf-8')
SEEDS = (123, 456, 789, 2026)
ARMS16 = ['E0-DY', 'KDL-FF', 'SHUF-FF']
# The shuffle rule of SHUF-D (addendum 14), copied verbatim so that SHUF-FF follows the same rule.
SHUFFLE_SRC = b14.A14_CODE[b14.A14_CODE.index('def shuffled_logits'):b14.A14_CODE.index('SHUF_SEEDS =')]

A16_MD = ('### 6c. Teacher FF-T (addendum 16)\n'
          'FF-T is the OpenAI CLIP ViT-L/14 vision encoder (revision pinned for GenD\'s configuration), frozen, with a '
          'linear logistic head fitted on the FF++ c23 training frames (real and the four manipulations) and chosen by FF++ '
          'validation video AUROC over C ∈ {0.01, 0.1, 1, 10, 100} (ties to the smaller C). Features (L2-normalised pooled '
          'class token, GenD\'s preprocessing) and the head are cached on Drive; the cell writes `teacher_fft_diag.json`. '
          'SHUF-FF permutes the FF-T logits within (label, kind) groups by the rule of SHUF-D.')

A16_CODE = r'''# ---- addendum 16: teacher FF-T = frozen OpenAI CLIP ViT-L/14 + linear head fitted and selected on FF++ only ----
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

FFT_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
FFT_VAL_FLOOR = 0.75              # catches a broken pipeline only (addendum 16, pre-flight 2); not a quality target
FFT_COHORTS = ('DFD', 'WildDF')   # held-out cohorts on which FF-T is described (not DF40)

def clip_vision_openai():
    """OpenAI CLIP ViT-L/14 vision tower at the revision pinned for GenD's configuration; the weight file is hashed."""
    try:
        path = Path(hf_hub_download(TCFG['clip_id'], 'model.safetensors', revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf'))
        from safetensors.torch import load_file
        sd = load_file(str(path))
    except Exception as e:
        if 'EntryNotFound' not in type(e).__name__:
            raise
        path = Path(hf_hub_download(TCFG['clip_id'], 'pytorch_model.bin', revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf'))
        sd = torch.load(path, map_location='cpu', weights_only=True)
    vision = CLIPVisionModel(CLIPVisionConfig.from_pretrained(TCFG['clip_id'], revision=TCFG['clip_revision'], cache_dir=LOCAL/'hf'))
    want = [k for k in vision.state_dict() if 'position_ids' not in k]
    miss = [k for k in want if k not in sd]
    if miss:
        raise ValueError('CLIP key mismatch: ' + str(miss[:5]))
    vision.load_state_dict({k: sd[k] for k in want}, strict=False)
    del sd
    return vision.eval().requires_grad_(False), dict(file=path.name, sha256=file_hash(path), bytes=int(path.stat().st_size))

def clip_in(x01):
    """[0, 1] N,3,H,W on the GPU -> CLIP input at 224 px, exactly as GenD's cache (bicubic, antialias, CLIP mean/std)."""
    x = F.interpolate(x01, size=(224, 224), mode='bicubic', antialias=True, align_corners=False).clamp_(0, 1)
    return (x - CLIP_MEAN) / CLIP_STD

@torch.inference_mode()
def clip_feats(vision, x_u8, desc):
    out = []
    for i in tqdm(range(0, len(x_u8), CFG['teacher_batch']), desc=desc, mininterval=10):
        x = torch.as_tensor(np.ascontiguousarray(x_u8[i:i + CFG['teacher_batch']])).to(DEVICE, non_blocking=True).float().div_(255)
        with torch.autocast('cuda', dtype=torch.float16):
            f = F.normalize(vision(pixel_values=clip_in(x)).pooler_output.float(), dim=1)
        out.append(f.float().cpu())
    f = torch.cat(out)
    if not torch.isfinite(f).all():
        raise FloatingPointError('FF-T feature not finite')
    return f

def ff_val_video_auc(meta, p):
    """FF++ validation video AUROC exactly as val_metrics: mean frame probability per video, SBI videos excluded."""
    m = meta.assign(p=np.asarray(p, float))
    v = video_table(m, ['p']); kinds = m.groupby('video').kind.first().reindex(v.video).to_numpy()
    ff = kinds != KIND_SBI
    return auc(v.label[ff], v.p[ff])

def fit_fft_head(Xtr, ytr, Xval, val_meta, grid=FFT_C_GRID):
    """Logistic head for every C (ascending); keeps the best FF++ val video AUROC, ties to the smaller C."""
    rows, best = [], None
    for C in grid:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always', ConvergenceWarning)
            clf = LogisticRegression(C=C, class_weight='balanced', solver='lbfgs', max_iter=5000).fit(Xtr, ytr)
        a = ff_val_video_auc(val_meta, 1 / (1 + np.exp(-clf.decision_function(Xval))))
        rows.append(dict(C=C, val_video_auc=a, n_iter=int(np.max(clf.n_iter_)),
                         converged=not any(issubclass(x.category, ConvergenceWarning) for x in w)))
        if best is None or a > best[0]:
            best = (a, C, clf)
    a, C, clf = best
    return dict(C=C, val_video_auc=a, coef=clf.coef_.astype(np.float64), intercept=clf.intercept_.astype(np.float64), grid=rows)

def head_logit(X, head):
    return (np.asarray(X, np.float64) @ head['coef'].ravel() + float(head['intercept'][0])).astype(np.float32)

class FFTeacher(nn.Module):
    """FF-T on the evaluation view of the students (ImageNet-normalised N,3,s,s from gpu_view) -> logit N."""
    def __init__(self, vision, coef, intercept):
        super().__init__()
        self.vision, self.head = vision, nn.Linear(coef.shape[-1], 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(coef, dtype=torch.float32).view(1, -1))
            self.head.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32).view(1))
    def forward(self, x_norm):
        x = (x_norm.float() * STD + MEAN).clamp_(0, 1)
        with torch.autocast('cuda', dtype=torch.float16):
            f = F.normalize(self.vision(pixel_values=clip_in(x)).pooler_output.float(), dim=1)
        with torch.autocast('cuda', enabled=False):
            return self.head(f.float()).flatten()

_fsig = digest([TCFG['clip_id'], TCFG['clip_revision'], DATA_SIG, 'fft-v1'])[:16]
FFT_FEAT_CACHE = WORK/'teacher_cache'/f'fft_feats_{_fsig}.pt'
FFT_HEAD_CACHE = WORK/'teacher_cache'/f'fft_head_{_fsig}.pt'
if FFT_FEAT_CACHE.is_file():
    FEATS = torch.load(FFT_FEAT_CACHE, weights_only=True); print('READ FF-T feature cache', FFT_FEAT_CACHE.name)
else:
    _vision, _w = clip_vision_openai()
    _vision.to(DEVICE)
    FEATS = dict({n: clip_feats(_vision, s['x'], f'FF-T features {n}') for n, s in (('train', TRAIN), ('val', VAL))}, weights=_w)
    del _vision; torch.cuda.empty_cache()
    torch.save(FEATS, LOCAL/'fft_feats.pt'); copy_atomic(LOCAL/'fft_feats.pt', FFT_FEAT_CACHE)
if len(FEATS['train']) != len(TRAIN['y']) or len(FEATS['val']) != len(VAL['y']):
    raise ValueError(f'{FFT_FEAT_CACHE.name}: wrong length')
if FFT_HEAD_CACHE.is_file():
    HEAD = torch.load(FFT_HEAD_CACHE, weights_only=False); print('READ FF-T head', FFT_HEAD_CACHE.name)
else:
    _tr = TRAIN['kind'] != KIND_SBI                     # real and the four FF++ manipulations only
    HEAD = fit_fft_head(FEATS['train'].numpy()[_tr].astype(np.float64), TRAIN['y'][_tr].astype(int),
                        FEATS['val'].numpy().astype(np.float64), VAL['meta'])
    HEAD['train_frames'] = int(_tr.sum())
    torch.save(HEAD, LOCAL/'fft_head.pt'); copy_atomic(LOCAL/'fft_head.pt', FFT_HEAD_CACHE)
HEAD_SHA = hashlib.sha256(np.r_[HEAD['coef'].ravel(), HEAD['intercept']].tobytes()).hexdigest()
TRAIN['t_logit_ff'] = torch.from_numpy(head_logit(FEATS['train'].numpy(), HEAD))
VAL['t_logit_ff'] = torch.from_numpy(head_logit(FEATS['val'].numpy(), HEAD))
FFT_WEIGHTS = FEATS['weights']
_val_feats = FEATS['val']                            # kept for the evaluation-path check below
del FEATS; gc.collect()

FFT_MODEL = None
def fft_model():
    """FF-T for scoring test frames (loaded on demand: it is not needed during training)."""
    global FFT_MODEL
    if FFT_MODEL is None:
        _v, _w = clip_vision_openai()
        if _w['sha256'] != FFT_WEIGHTS['sha256']:
            raise IOError('CLIP weights differ from those of the FF-T feature cache')
        FFT_MODEL = FFTeacher(_v, HEAD['coef'], HEAD['intercept']).eval()
    return FFT_MODEL.to(DEVICE)

def col_provenance(c):
    if c == 'FFT_teacher':
        return dict(seed=None, code_sha='teacher-ff', clip_id=TCFG['clip_id'], clip_revision=TCFG['clip_revision'],
                    clip_weight_sha=FFT_WEIGHTS['sha256'], head_C=HEAD['C'], head_sha=HEAD_SHA)
    return train_provenance(c)

# ---- shuffled FF-T (SHUF-FF): the rule of SHUF-D, one fixed permutation per seed ----
''' + SHUFFLE_SRC + r'''
SHUF_SEEDS = sorted({s for s, a in RUNS if ARMS[a].get('t_key') == 't_logit_ffshuf'})
SHUF_DIAG = {}
_yt, _kt = torch.from_numpy(TRAIN['y']), torch.from_numpy(TRAIN['kind'])
_cov = lambda z, m: float(kd_gate(z[m], _yt[m], _kt[m], 'c', CFG['loss']['tau'], 1.0).float().mean())
_nosbi = torch.from_numpy(TRAIN['kind'] != KIND_SBI)
for seed in SHUF_SEEDS:
    orig = TRAIN['t_logit_ff']
    z, groups = shuffled_logits(orig, TRAIN['y'], TRAIN['kind'], seed)
    TRAIN[f't_logit_ffshuf_s{seed}'] = z
    SHUF_DIAG[seed] = dict(
        within_group_multisets_equal=all(torch.equal(torch.sort(z[torch.from_numpy(g)]).values,
                                                     torch.sort(orig[torch.from_numpy(g)]).values) for g in groups),
        group_sizes={f'label{int(TRAIN["y"][g[0]])}_kind{int(TRAIN["kind"][g[0]])}': int(len(g)) for g in groups},
        frames_changed=float((z != orig).float().mean()),
        corr_with_original=float(np.corrcoef(z.numpy(), orig.numpy())[0, 1]),
        gate_c_coverage_shuffled=_cov(z, _nosbi), gate_c_coverage_original=_cov(orig, _nosbi),
        sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest())

# ---- diagnostics: FF-T beside GenD; the evaluation path against the cached logits ----
_pick = np.sort(np.random.default_rng(0).choice(len(VAL['y']), min(256, len(VAL['y'])), replace=False))
_m = fft_model()                                     # moved to the GPU outside inference mode
with torch.no_grad():
    _ze = torch.cat([_m(gpu_view(VAL['x'][_pick[i:i + 64]], False, size=224)).float().cpu() for i in range(0, len(_pick), 64)]).numpy()
del _m; FFT_MODEL = None; gc.collect(); torch.cuda.empty_cache()     # scoring loads a fresh copy
_zc = VAL['t_logit_ff'].numpy()[_pick]
FFT_DIAG = dict(weights=FFT_WEIGHTS, head=dict(C=HEAD['C'], grid=HEAD['grid'], train_frames=HEAD.get('train_frames'), sha256=HEAD_SHA),
                val_video_auc=float(HEAD['val_video_auc']), val_floor=FFT_VAL_FLOOR,
                fft=_teacher_diag('t_logit_ff'), gend=TA_DIAG['gend'],
                eval_path_vs_cache_val=dict(frames=int(len(_pick)), corr=float(np.corrcoef(_ze, _zc)[0, 1]),
                                            max_abs_diff=float(np.abs(_ze - _zc).max())),
                shuffled=SHUF_DIAG)
del _val_feats
atomic_json(WORK/'teacher_fft_diag.json', json.loads(json.dumps(FFT_DIAG, default=float)))
print(json.dumps(FFT_DIAG, indent=1, default=float)[:3000])
'''


def a12_code_for_a16():
    """Addendum-12 teacher cell with the seed-matched key extended to the shuffled FF-T."""
    return rep(b12.A12_CODE, "    return f'{k}_s{seed}' if k == 't_logit_ta' else k\n",
               "    return f'{k}_s{seed}' if k in ('t_logit_ta', 't_logit_ffshuf') else k      # addendum 16: shuffled FF-T\n",
               'a12_teachers')


def patch16(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum12_dryrun' if DRY_RUN else 'work/BAKD_addendum12')",
                   "WORK = ROOT / ('work/BAKD_addendum16_dryrun' if DRY_RUN else 'work/BAKD_addendum16')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum12_dryrun' if DRY_RUN else '/content/bakd_addendum12')",
                   "LOCAL = Path('/content/bakd_addendum16_dryrun' if DRY_RUN else '/content/bakd_addendum16')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum12_dryrun'", "DRY_RUN = MODE == 'addendum16_dryrun'", name)
        body = rep(body, "os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # addendum 12: deterministic cuBLAS\n",
                   "os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # addendum 12/16: deterministic cuBLAS\n", name)
        body = rep(body, "S6_HELDOUT = ROOT / 'work/BAKD_addendum7/heldout'   # session S6 held-out predictions (addendum 7): read only, optional\n",
                   "A12_WORK = ROOT / 'work/BAKD_addendum12'     # addendum 12 (deterministic session): read only, must be finished\n", name)
        body = rep(body, "# Addendum 12 (exploratory, pre-specified 2026-12-12): deterministic session; teacher assistant; consistent view.\n"
                         "ADD_ARMS = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']\n"
                         "RUN_PLAN = {s: [a for a in ADD_ARMS if a != 'E0-DR' or s == 123] for s in (123, 456, 789, 2026)}\n",
                   "# Addendum 16 (exploratory, frozen 2026-12-18): a teacher selected on FF++ only, deterministic setting of addendum 12.\n"
                   f"ADD_ARMS = {ARMS16!r}\n"
                   f"RUN_PLAN = {{s: [a for a in ADD_ARMS if a != 'E0-DY' or s == 123] for s in {SEEDS!r}}}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DR']]}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DY']]}\n", name)
        body = rep(body, "BLOCK = {'E0': 0, 'KD': 0, 'E0-D': 1, 'KD-D': 1, 'E0-DR': 1, 'KDL-G-D': 2, 'KDL-TA-D': 2, 'KD-CV-D': 3}\n",
                   "BLOCK = {'E0': 0, 'KD': 0, 'E0-DY': 1, 'KDL-FF': 2, 'SHUF-FF': 3}\n", name)
        body = rep(body, "# Addendum 12: blocks in order (E0-D/KD-D/E0-DR, then KDL-G-D/KDL-TA-D, then KD-CV-D), seed by seed inside a block,\n",
                   "# Addendum 16: E0-DY first (the determinism check across notebooks), then KDL-FF seed by seed, then SHUF-FF,\n", name)
        body = rep(body, "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n",
                   "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n"
                   "# Addendum 16. E0-DY repeats addendum 12's E0-D on seed 123 (determinism across notebooks); KDL-FF is KDL-G-D with\n"
                   "# the FF-T logit in place of GenD's; SHUF-FF is KDL-FF with the FF-T logits shuffled within (label, kind) groups.\n"
                   "ARMS['E0-DY'] = dict(sbi=False, kd=False, gate='none')\n"
                   "ARMS['KDL-FF'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0), t_key='t_logit_ff')\n"
                   "ARMS['SHUF-FF'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0), t_key='t_logit_ffshuf')\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum12'", "EXPERIMENT = 'BAKD-addendum16'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'E0-D': 26,", "T4_MIN = {'E0-DY': 26, 'KDL-FF': 28, 'SHUF-FF': 28, 'E0-D': 26,", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1d. Addendum 16: the arms differ only as pre-specified; teacher FF-T; the shuffled FF-T; addendum 12 is finished.\n"
                   "need(ARMS.get('E0-DY', ARMS_BASE['E0']) == ARMS_BASE['E0'], 'E0-DY is not the E0 recipe')\n"
                   "_kdl = dict(ARMS_BASE['KD'], loss=dict(beta=0.0))           # KDL-G-D of addendum 12\n"
                   "if 'KDL-FF' in ARMS:\n"
                   "    need(ARMS['KDL-FF'] == dict(_kdl, t_key='t_logit_ff'), 'KDL-FF differs from KDL-G-D in more than the teacher')\n"
                   "if 'SHUF-FF' in ARMS:\n"
                   "    need(ARMS['SHUF-FF'] == dict(_kdl, t_key='t_logit_ffshuf'), 'SHUF-FF differs from KDL-FF in more than the shuffle')\n"
                   "need(len(TRAIN['t_logit_ff']) == len(TRAIN['y']) and len(VAL['t_logit_ff']) == len(VAL['y']), 'FF-T logits: wrong length')\n"
                   "need(bool(torch.isfinite(TRAIN['t_logit_ff']).all() and torch.isfinite(VAL['t_logit_ff']).all()), 'FF-T logits not finite')\n"
                   "need(DRY_RUN or FFT_DIAG['val_video_auc'] >= FFT_VAL_FLOOR,\n"
                   "     f\"FF-T: FF++ val video AUROC {FFT_DIAG['val_video_auc']:.3f} < {FFT_VAL_FLOOR} (broken teacher pipeline?)\")\n"
                   "# 1e. KDL-FF given the GenD cache reproduces the KDL-G-D loss exactly: the teacher cache is the only difference.\n"
                   "if 'KDL-FF' in ARMS:\n"
                   "    _cf = lambda a: dict(a, **{**CFG['loss'], **a.get('loss', {})})\n"
                   "    _ii = np.sort(np.r_[np.flatnonzero(TRAIN['kind'] == KIND_REAL)[:32], np.flatnonzero(TRAIN['kind'] == KIND_FF)[:32]])\n"
                   "    _g = torch.Generator().manual_seed(0)\n"
                   "    _sl, _sp = torch.randn(len(_ii), generator=_g), F.normalize(torch.randn(len(_ii), TRAIN['t_feat'].shape[1], generator=_g), dim=1)\n"
                   "    _args = (_sl, _sp, torch.from_numpy(TRAIN['y'][_ii]), TRAIN['t_logit'][_ii].float(), TRAIN['t_feat'][_ii].float(),\n"
                   "             torch.from_numpy(TRAIN['kind'][_ii]))\n"
                   "    need(float(bakd_loss(*_args, _cf(ARMS['KDL-FF']))[0]) == float(bakd_loss(*_args, _cf(_kdl))[0]),\n"
                   "         'KDL-FF does not reproduce the KDL-G-D loss given the GenD cache')\n"
                   "for _sd in SHUF_SEEDS:\n"
                   "    _d = SHUF_DIAG[_sd]\n"
                   "    need(_d['within_group_multisets_equal'], f'seed {_sd}: shuffling changed a group multiset')\n"
                   "    need(_d['gate_c_coverage_shuffled'] == _d['gate_c_coverage_original'], f'seed {_sd}: gate coverage changed')\n"
                   "    need(DRY_RUN or _d['frames_changed'] > 0.9, f\"seed {_sd}: only {_d['frames_changed']:.2f} of the logits moved\")\n"
                   "def a12_run(arm, seed):\n"
                   "    c = sorted(p for p in (A12_WORK/'runs').glob(f'{arm}_s{seed}_*') if (p/'completed.json').is_file())\n"
                   "    if len(c) != 1:\n"
                   "        raise IOError(f'addendum 12, {arm} seed {seed}: expected one completed run, found {len(c)}')\n"
                   "    return c[0]\n"
                   "if not DRY_RUN:\n"
                   "    need((A12_WORK/'results_addendum12'/'provenance.json').is_file(), 'addendum 12 is not finished: run it first')\n"
                   "    try:\n"
                   "        _r = a12_run('E0-D', 123)\n"
                   "        need((_r/'best.pt').is_file() and (_r/'final.pt').is_file(), 'addendum 12 E0-D seed 123: checkpoints missing')\n"
                   "    except Exception as e:\n"
                   "        need(False, str(e))\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = A12_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-12 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@{w}' in head for a in ('E0-D', 'KDL-G-D') for s in (123, 456, 789, 2026)\n"
                   "                     for w in ('best', 'final')), f'{ds}: addendum-12 file lacks E0-D/KDL-G-D columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS or c == 'FFT_teacher' for c in head),\n"
                   "                 f'{ds}: already holds addendum-16 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((A12_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-12 held-out predictions missing: {name}')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n",
                   "    src = A12_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 + addendum-12 columns\n", name)
    elif name == 'eval':
        body = rep(body, "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n",
                   "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n"
                   "if not all('FFT_teacher' in h for h in _have):     # addendum 16: FF-T, description only, once per set\n"
                   "    ALL_MODELS['FFT_teacher'] = fft_model(); MODEL_SIZE['FFT_teacher'] = 224\n", name)
        body = rep(body, "dict(train_provenance(c) if c != 'GenD_teacher' else", "dict(col_provenance(c) if c != 'GenD_teacher' else", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n",
                   "        base = pd.read_csv(A12_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 + addendum-12 columns\n", name)
        body = rep(body, "with_teacher = DRY_RUN\n",
                   "ho_new['FFT_teacher'] = fft_model(); MODEL_SIZE['FFT_teacher'] = 224     # addendum 16: FF-T on DFD and WildDF only\n"
                   "HO_ALL = dict(ho_new)\n"
                   "with_teacher = DRY_RUN\n", name)
        body = rep(body, "for name, info in LOCK['sets'].items():\n    out_csv = HO_DIR/f'{name}.csv.gz'\n",
                   "for name, info in LOCK['sets'].items():\n"
                   "    ho_new = {k: v for k, v in HO_ALL.items() if k != 'FFT_teacher' or name in FFT_COHORTS}\n"
                   "    out_csv = HO_DIR/f'{name}.csv.gz'\n", name)
        body = rep(body, "    meta = {c: dict(train_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE) for c in new_cols}\n",
                   "    meta = {c: dict(col_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE) for c in sorted(ho_new)}\n", name)
        body = rep(body, "ho_new.clear(); gc.collect(); torch.cuda.empty_cache()",
                   "ho_new.clear(); HO_ALL.clear(); gc.collect(); torch.cuda.empty_cache()", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM12_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM16_STATS, encoding='utf-8')", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD),\n"
                         "                    *(['--extra-heldout-dir', str(S6_HELDOUT)] if not DRY_RUN and S6_HELDOUT.is_dir() else [])]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]", name)
        body = rep(body, "addendum12_stats_sha=hashlib.sha256(ADDENDUM12_STATS.encode()).hexdigest()",
                   "addendum16_stats_sha=hashlib.sha256(ADDENDUM16_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum12'", "RES_ADD = WORK/'results_addendum16'", name)
        body = rep(body, "    print('replicate E0-DR vs E0-D (seed 123), identical checkpoints:', {w: d['identical'] for w, d in DETERMINISM['replicate_s123'].items()})\n",
                   "    print('replicate E0-DR vs E0-D (seed 123), identical checkpoints:', {w: d['identical'] for w, d in DETERMINISM['replicate_s123'].items()})\n"
                   "# addendum 16: E0-DY here against E0-D of the addendum-12 notebook (seed 123)\n"
                   "if (123, 'E0-DY') in RUNS and not DRY_RUN:\n"
                   "    _ref = a12_run('E0-D', 123)\n"
                   "    DETERMINISM['cross_notebook_s123'] = {w: dict(A12_E0_D=file_hash(_ref/f'{w}.pt'), E0_DY=file_hash(run_dir('E0-DY', 123)/f'{w}.pt'))\n"
                   "                                          for w in ('best', 'final')}\n"
                   "    for w, d in DETERMINISM['cross_notebook_s123'].items():\n"
                   "        d['identical'] = d['A12_E0_D'] == d['E0_DY']\n"
                   "    DETERMINISM['a12_gpus'] = sorted({json.loads(l)['gpu'] for l in (_ref/'sessions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()})\n"
                   "    print('E0-DY vs addendum-12 E0-D (seed 123), identical checkpoints:',\n"
                   "          {w: d['identical'] for w, d in DETERMINISM['cross_notebook_s123'].items()})\n", name)
        body = rep(body, "teacher_assistant=TA_INFO,", "teacher_assistant=TA_INFO, teacher_fft=json.loads((WORK/'teacher_fft_diag.json').read_text(encoding='utf-8')),", name)
        body = rep(body, "print('ADDENDUM 12 COMPLETE ->', RES_ADD)", "print('ADDENDUM 16 COMPLETE ->', RES_ADD)", name)
    return body


def build(mode, filename, title):
    intro = ('This notebook runs the **exploratory** addendum 16 (`input/ideas/lightweight-negative-analysis-addendum-16.md`, '
             'frozen and committed before any run) in the deterministic setting of addendum 12: a teacher FF-T selected on FF++ '
             'only (frozen OpenAI CLIP ViT-L/14 + a linear head), logit-only KD from it (KDL-FF), the same with its logits shuffled '
             'within (label, kind) groups (SHUF-FF), and a repeat of addendum 12\'s E0-D on seed 123 (E0-DY); seeds 123, 456, '
             '789 and 2026. **Addendum 12 must be finished first.** It reads `work/BAKD_eval`, `work/BAKD_addendum` and '
             '`work/BAKD_addendum12` read-only and writes only to its own folder. Use a **T4 GPU** and **Run all**; every stage '
             'resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a16-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'student'):
            order += [('md', 'a12_teachers', b12.A12_MD), ('code', 'a12_teachers', a12_code_for_a16()),
                      ('md', 'a16_teacher', A16_MD), ('code', 'a16_teacher', A16_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM12_STATS = None\nADDENDUM16_STATS = {stats16!r}\n')
        if name == 'cost':
            body = ('### 10b. Inference cost\nNot measured in addendum 16 (the student network is unchanged).'
                    if kind == 'md' else 'COST = {}   # addendum 16: no cost measurement (unchanged student network)')
        elif kind == 'code' and name not in ('a12_teachers', 'a16_teacher'):
            body = patch16(name, b12.patch12(name, ba.patch(name, body)))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a16-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    train_cells = ('core', 'data', 'student', 'a12_teachers', 'a16_teacher')
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code' and c.id.split('-', 3)[-1] in train_cells)
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum16.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    d = build('addendum16_dryrun', 'MobileNetV4_addendum16_dryrun.ipynb',
              'DRY RUN of addendum 16 (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    f = build('addendum16', 'MobileNetV4_addendum16.ipynb',
              'Addendum 16 — a teacher selected on FF++ only (exploratory)')
    assert d == f
