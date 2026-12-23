"""Build the addendum-17 notebooks (input/ideas/lightweight-negative-analysis-addendum-17.md), each with a dry-run twin:
  MobileNetV4_addendum17_order{,_dryrun}.ipynb      — part A: E0-O and KD-O (registered E0 and KD, standard session,
      arm-first order), built like Addendum 14 part B on the addendum-1 builder; base predictions from Addendum 14 part B;
      writes work/BAKD_addendum17_order
  MobileNetV4_addendum17_fp32_mclip{,_dryrun}.ipynb — parts B and C: E0-F and KD-F (seed 123, FP32 training) in the
      deterministic setting of Addendum 12, and the MobileCLIP-S0 linear probe (column MCLIP_probe), built like Addendum 16
      on the addendum-12 builder; base predictions from Addendum 12; writes work/BAKD_addendum17
Every patch is asserted. The notebooks read earlier work folders read only. No new data.
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


b12 = _load('build_addendum12', here.parent/'BAKD_addendum12/build_addendum12.py')
ba = b12.ba
rep = ba.rep
stats17 = (here/'addendum17_stats.py').read_text(encoding='utf-8')
SEEDS = (123, 456, 789, 2026)
O_ARMS = ['E0-O', 'KD-O']
F_ARMS = ['E0-F', 'KD-F']
MCLIP_REVISION = '7628ba98854d84a318027e036c582df9841c556b'


def write(cells, filename, mode, prefix, train_cells):
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code' and c.id.split('-', 3)[-1] in train_cells)
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum17.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


def add_cell(cells, kind, name, body, prefix):
    cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
    cell.id = f'{prefix}-{len(cells):02d}-{name}'
    if kind == 'code':
        ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
    cells.append(cell)


# ------------------------------------------------------------------ part A: training order (standard session) -------
def patch_order(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum17_order_dryrun' if DRY_RUN else 'work/BAKD_addendum17_order')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum17o_dryrun' if DRY_RUN else '/content/bakd_addendum17o')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum17_order_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 17, part A (exploratory, frozen 2026-12-19): the registered E0 and KD recipes in a standard\n"
                   "# (non-deterministic) session, trained arm first (all E0-O seeds, then all KD-O seeds); Addendum 14 part B\n"
                   "# trained the same recipes seed first (arms E0-N and KD-N).\n"
                   f"ADD_ARMS = {O_ARMS!r}\n"
                   f"RUN_PLAN = {{s: list(ADD_ARMS) for s in {SEEDS!r}}}\n"
                   "A14S_WORK = ROOT / 'work/BAKD_addendum14_session'   # Addendum 14 part B: read only, must be finished\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: list(ADD_ARMS), 456: list(ADD_ARMS)}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD', 'LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'SBI', 'DEG', 'RES320', 'KD-nogate']\n",
                   "PRIORITY = ['E0-O', 'KD-O']      # addendum 17: arm first (every E0-O seed, then every KD-O seed)\n", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   "ARMS['E0-O'] = dict(sbi=False, kd=False, gate='none')      # addendum 17: = E0\n"
                   "ARMS['KD-O'] = dict(sbi=False, kd=True, gate='c')          # addendum 17: = KD\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum17-order'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'E0-O': 18, 'KD-O': 20, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum 17, part A: the two arms are the registered recipes; Addendum 14 part B is finished.\n"
                   "need(ARMS['E0-O'] == ARMS_BASE['E0'] and ARMS['KD-O'] == ARMS_BASE['KD'], 'E0-O/KD-O differ from E0/KD')\n"
                   "need(RUNS == sorted(RUNS, key=lambda r: (PRIORITY.index(r[1]), r[0])), 'training order is not arm first')\n"
                   "if not DRY_RUN:\n"
                   "    need((A14S_WORK/'results_addendum14_session'/'provenance.json').is_file(), 'Addendum 14 part B is not finished')\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = A14S_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'Addendum 14 part B predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@{w}' in head for a in ('E0-N', 'KD-N') for s in (123, 456, 789, 2026)\n"
                   "                     for w in ('best', 'final')), f'{ds}: Addendum 14 part B file lacks E0-N/KD-N columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-17 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((A14S_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'Addendum 14 part B held-out predictions missing: {name}')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = EVAL_WORK/'eval'/FROZEN_CODE_SIG\n",
                   "    src = A14S_WORK/'eval'/FROZEN_CODE_SIG          # paper + Addendum 14 part B columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(EVAL_WORK/'heldout'/f'{name}.csv.gz')\n",
                   "        base = pd.read_csv(A14S_WORK/'heldout'/f'{name}.csv.gz')     # paper + Addendum 14 part B columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM17_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum17_stats_sha=hashlib.sha256(ADDENDUM17_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum17_order'", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD), '--part', 'order']", name)
        body = rep(body, "                                            cost=COST, training_order=",
                   "                                            training_order=", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 17 (order) COMPLETE ->', RES_ADD)", name)
    return body


def build_order(mode, filename, title):
    intro = ('This notebook runs part A of the **exploratory** addendum 17 (`input/ideas/lightweight-negative-analysis-addendum-17.md`, '
             'frozen and committed before any run): the registered E0 and KD recipes, seeds 123, 456, 789 and 2026, in a standard '
             'training session trained **arm first** (arms E0-O and KD-O), against Addendum 14 part B (seed first). '
             '**Addendum 14 part B must be finished first.** It reads `work/BAKD_eval`, `work/BAKD_addendum` and '
             '`work/BAKD_addendum14_session` read-only and writes only to its own folder. Use a T4 GPU and **Run all**; every '
             'stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a17o-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight', 'cost')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM17_STATS = {stats17!r}\n')
        if kind == 'code':
            body = patch_order(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        add_cell(cells, kind, name, body, 'bakd-a17o')
    return write(cells, filename, mode, 'bakd-a17o', ('core', 'data', 'student'))


# ------------------------------------------------------------------ parts B and C: FP32 and the MobileCLIP probe -----
A17_MD = ('### 6c. MobileCLIP-S0 linear probe (addendum 17, part C)\n'
          'The MobileCLIP-S0 image encoder (timm `fastvit_mci0.apple_mclip`, weights `apple/mobileclip_s0_timm` at a pinned '
          'revision, licence `apple-amlr`, research use only), frozen; its 512-d image embedding, L2-normalised, from the face '
          'crop resized to 256 px (bicubic, antialiased, values in [0, 1]). A logistic head is fitted on the FF++ c23 training '
          'frames (no SBI) and chosen by FF++ validation video AUROC over C ∈ {0.01, 0.1, 1, 10, 100} (ties to the smaller C), '
          'exactly as FF-T of addendum 16. Features and head are cached on Drive; the cell writes `probe_diag.json`. The probe '
          'is scored as column `MCLIP_probe` and is never used as a teacher.')

A17_CODE = r'''# ---- addendum 17, part C: MobileCLIP-S0 image encoder (frozen) + linear probe fitted and selected on FF++ only ----
import warnings
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning

MCLIP = dict(arch='fastvit_mci0.apple_mclip', hub_id='apple/mobileclip_s0_timm', revision=''' + repr(MCLIP_REVISION) + r''',
             file='pytorch_model.bin', size=256, licence='apple-amlr')
PROBE_C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
PROBE_VAL_FLOOR = 0.75            # catches a broken pipeline only (addendum 17, pre-flight 3); not a quality target
PROBE_COHORTS = ('DFD', 'WildDF')

def mclip_encoder():
    """MobileCLIP-S0 image encoder at the pinned revision (strict key match); the weight file is hashed."""
    path = Path(hf_hub_download(MCLIP['hub_id'], MCLIP['file'], revision=MCLIP['revision'], cache_dir=LOCAL/'hf'))
    m = timm.create_model(MCLIP['arch'], pretrained=True, pretrained_cfg_overlay=dict(file=str(path), source=''))
    cfg = m.pretrained_cfg
    if tuple(cfg['mean']) != (0.0, 0.0, 0.0) or tuple(cfg['std']) != (1.0, 1.0, 1.0) or m.num_classes != 512:
        raise ValueError(f'unexpected MobileCLIP-S0 configuration: {cfg.get("mean")}, {cfg.get("std")}, {m.num_classes}')
    return m.eval().requires_grad_(False), dict(file=path.name, sha256=file_hash(path), bytes=int(path.stat().st_size),
                                                hub_id=MCLIP['hub_id'], revision=MCLIP['revision'])

def mclip_in(x01):
    """[0, 1] N,3,H,W on the GPU -> MobileCLIP-S0 input (256 px, bicubic, antialiased; mean 0, std 1)."""
    return F.interpolate(x01, size=(MCLIP['size'],) * 2, mode='bicubic', antialias=True, align_corners=False).clamp_(0, 1)

@torch.inference_mode()
def mclip_feats(enc, x_u8, desc):
    out = []
    for i in tqdm(range(0, len(x_u8), CFG['teacher_batch']), desc=desc, mininterval=10):
        x = torch.as_tensor(np.ascontiguousarray(x_u8[i:i + CFG['teacher_batch']])).to(DEVICE, non_blocking=True).float().div_(255)
        with torch.autocast('cuda', dtype=torch.float16):
            f = F.normalize(enc(mclip_in(x)).float(), dim=1)
        out.append(f.float().cpu())
    f = torch.cat(out)
    if not torch.isfinite(f).all():
        raise FloatingPointError('MobileCLIP feature not finite')
    return f

def ff_val_video_auc(meta, p):
    """FF++ validation video AUROC exactly as val_metrics: mean frame probability per video, SBI videos excluded."""
    m = meta.assign(p=np.asarray(p, float))
    v = video_table(m, ['p']); kinds = m.groupby('video').kind.first().reindex(v.video).to_numpy()
    ff = kinds != KIND_SBI
    return auc(v.label[ff], v.p[ff])

def fit_probe_head(Xtr, ytr, Xval, val_meta, grid=PROBE_C_GRID):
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

class MclipProbe(nn.Module):
    """The probe on the evaluation view of the students (ImageNet-normalised N,3,s,s from gpu_view) -> logit N."""
    def __init__(self, enc, coef, intercept):
        super().__init__()
        self.enc, self.head = enc, nn.Linear(coef.shape[-1], 1)
        with torch.no_grad():
            self.head.weight.copy_(torch.as_tensor(coef, dtype=torch.float32).view(1, -1))
            self.head.bias.copy_(torch.as_tensor(intercept, dtype=torch.float32).view(1))
    def forward(self, x_norm):
        x = (x_norm.float() * STD + MEAN).clamp_(0, 1)
        with torch.autocast('cuda', dtype=torch.float16):
            f = F.normalize(self.enc(mclip_in(x)).float(), dim=1)
        with torch.autocast('cuda', enabled=False):
            return self.head(f.float()).flatten()

_psig = digest([MCLIP['hub_id'], MCLIP['revision'], DATA_SIG, 'mclip-probe-v1'])[:16]
PROBE_FEAT_CACHE = WORK/'probe_cache'/f'mclip_feats_{_psig}.pt'
PROBE_HEAD_CACHE = WORK/'probe_cache'/f'mclip_head_{_psig}.pt'
if PROBE_FEAT_CACHE.is_file():
    PFEATS = torch.load(PROBE_FEAT_CACHE, weights_only=True); print('READ probe feature cache', PROBE_FEAT_CACHE.name)
else:
    _enc, _w = mclip_encoder()
    _enc.to(DEVICE)
    PFEATS = dict({n: mclip_feats(_enc, s['x'], f'MobileCLIP features {n}') for n, s in (('train', TRAIN), ('val', VAL))}, weights=_w)
    del _enc; torch.cuda.empty_cache()
    torch.save(PFEATS, LOCAL/'mclip_feats.pt'); copy_atomic(LOCAL/'mclip_feats.pt', PROBE_FEAT_CACHE)
if len(PFEATS['train']) != len(TRAIN['y']) or len(PFEATS['val']) != len(VAL['y']):
    raise ValueError(f'{PROBE_FEAT_CACHE.name}: wrong length')
if PROBE_HEAD_CACHE.is_file():
    PHEAD = torch.load(PROBE_HEAD_CACHE, weights_only=False); print('READ probe head', PROBE_HEAD_CACHE.name)
else:
    _tr = TRAIN['kind'] != KIND_SBI                     # real and the four FF++ manipulations only
    PHEAD = fit_probe_head(PFEATS['train'].numpy()[_tr].astype(np.float64), TRAIN['y'][_tr].astype(int),
                           PFEATS['val'].numpy().astype(np.float64), VAL['meta'])
    PHEAD['train_frames'] = int(_tr.sum())
    torch.save(PHEAD, LOCAL/'mclip_head.pt'); copy_atomic(LOCAL/'mclip_head.pt', PROBE_HEAD_CACHE)
PHEAD_SHA = hashlib.sha256(np.r_[PHEAD['coef'].ravel(), PHEAD['intercept']].tobytes()).hexdigest()
PROBE_WEIGHTS = PFEATS['weights']
_pval = head_logit(PFEATS['val'].numpy(), PHEAD)
del PFEATS; gc.collect()

PROBE_MODEL = None
def probe_model():
    """The probe for scoring test frames (loaded on demand)."""
    global PROBE_MODEL
    if PROBE_MODEL is None:
        _e, _w = mclip_encoder()
        if _w['sha256'] != PROBE_WEIGHTS['sha256']:
            raise IOError('MobileCLIP weights differ from those of the probe feature cache')
        PROBE_MODEL = MclipProbe(_e, PHEAD['coef'], PHEAD['intercept']).eval()
    return PROBE_MODEL.to(DEVICE)

def col_provenance(c):
    if c == 'MCLIP_probe':
        return dict(seed=None, code_sha='mclip-probe', hub_id=MCLIP['hub_id'], revision=MCLIP['revision'],
                    weight_sha=PROBE_WEIGHTS['sha256'], head_C=PHEAD['C'], head_sha=PHEAD_SHA, size=MCLIP['size'])
    return train_provenance(c)

# ---- diagnostics: the evaluation path against the cached validation logits ----
_pick = np.sort(np.random.default_rng(0).choice(len(VAL['y']), min(256, len(VAL['y'])), replace=False))
_m = probe_model()                                   # moved to the GPU outside inference mode
with torch.no_grad():                                # the probe sees the crop at its own size, as at scoring
    _ze = torch.cat([_m(gpu_view(VAL['x'][_pick[i:i + 64]], False, size=MCLIP['size'])).float().cpu() for i in range(0, len(_pick), 64)]).numpy()
del _m; PROBE_MODEL = None; gc.collect(); torch.cuda.empty_cache()   # scoring loads a fresh copy
_zc = _pval[_pick]
PROBE_DIAG = dict(weights=PROBE_WEIGHTS, head=dict(C=PHEAD['C'], grid=PHEAD['grid'], train_frames=PHEAD.get('train_frames'), sha256=PHEAD_SHA),
                  val_video_auc=float(PHEAD['val_video_auc']), val_floor=PROBE_VAL_FLOOR, input_size=MCLIP['size'],
                  eval_path_vs_cache_val=dict(frames=int(len(_pick)), corr=float(np.corrcoef(_ze, _zc)[0, 1]),
                                              max_abs_diff=float(np.abs(_ze - _zc).max())))
atomic_json(WORK/'probe_diag.json', json.loads(json.dumps(PROBE_DIAG, default=float)))
print(json.dumps(PROBE_DIAG, indent=1, default=float)[:3000])
'''

COST_MD = ('### 10b. Inference cost (addendum 17, part C)\n'
           'Parameters, GMACs (FlopCounterMode) and batch-1 latency on one CPU thread (PyTorch, fp32) of the MobileCLIP-S0 probe at '
           '256 px, beside MNV4-S and EfficientNet-B0 at 224 px (one-logit heads), random weights (architecture only), ten '
           'interleaved rounds of 30 passes after 10 warm-up passes; median and per-round medians.')

COST_CODE = r'''from torch.utils.flop_counter import FlopCounterMode
def _gmacs(m, size):
    with FlopCounterMode(display=False) as fc:
        m(torch.randn(1, 3, size, size))
    return fc.get_total_flops() / 2 / 1e9

class _ProbeArch(nn.Module):                       # encoder + linear head, as scored
    def __init__(self):
        super().__init__()
        self.enc = timm.create_model(MCLIP['arch'], pretrained=False); self.head = nn.Linear(512, 1)
    def forward(self, x):
        return self.head(F.normalize(self.enc(x), dim=1)).flatten()

torch.manual_seed(0)
_COST_MODELS = {'MobileCLIP-S0 probe @256': (_ProbeArch().eval(), 256),
                'MNV4-S @224': (timm.create_model(MODEL_NAME, pretrained=False, num_classes=1).eval(), 224),
                'EfficientNet-B0 @224': (timm.create_model('efficientnet_b0', pretrained=False, num_classes=1).eval(), 224)}
_threads = torch.get_num_threads(); torch.set_num_threads(1)
_raw = {n: [] for n in _COST_MODELS}
_rng = random.Random(0)
_rounds, _iters, _warm = (2, 5, 2) if DRY_RUN else (10, 30, 10)
with torch.inference_mode():
    for _rd in range(_rounds):
        _order = list(_COST_MODELS); _rng.shuffle(_order)
        for n in _order:
            m, s = _COST_MODELS[n]; x = torch.randn(1, 3, s, s)
            for _ in range(_warm):
                m(x)
            ts = []
            for _ in range(_iters):
                t = time.perf_counter_ns(); m(x); ts.append((time.perf_counter_ns() - t) / 1e6)
            _raw[n].append(ts)
torch.set_num_threads(_threads)
COST = {n: dict(params_M=sum(p.numel() for p in m.parameters()) / 1e6, gmacs=_gmacs(m, s), size=s,
                cpu1t_median_ms=float(np.median([t for r in _raw[n] for t in r])),
                cpu1t_round_medians_ms=[float(np.median(r)) for r in _raw[n]])
        for n, (m, s) in _COST_MODELS.items()}
COST['_env'] = dict(cpu=next((l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')), 'unknown'),
                    torch=ENV['torch'], timm=ENV['timm'], rounds=_rounds, iters=_iters, warmup=_warm)
atomic_json(WORK/'cost_addendum17.json', COST)
del _COST_MODELS; gc.collect()
print(json.dumps(COST, indent=1))
'''


def patch17f(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum12_dryrun' if DRY_RUN else 'work/BAKD_addendum12')",
                   "WORK = ROOT / ('work/BAKD_addendum17_dryrun' if DRY_RUN else 'work/BAKD_addendum17')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum12_dryrun' if DRY_RUN else '/content/bakd_addendum12')",
                   "LOCAL = Path('/content/bakd_addendum17_dryrun' if DRY_RUN else '/content/bakd_addendum17')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum12_dryrun'", "DRY_RUN = MODE == 'addendum17_dryrun'", name)
        body = rep(body, "S6_HELDOUT = ROOT / 'work/BAKD_addendum7/heldout'   # session S6 held-out predictions (addendum 7): read only, optional\n",
                   "A12_WORK = ROOT / 'work/BAKD_addendum12'     # addendum 12 (deterministic session): read only, must be finished\n", name)
        body = rep(body, "# Addendum 12 (exploratory, pre-specified 2026-12-12): deterministic session; teacher assistant; consistent view.\n"
                         "ADD_ARMS = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']\n"
                         "RUN_PLAN = {s: [a for a in ADD_ARMS if a != 'E0-DR' or s == 123] for s in (123, 456, 789, 2026)}\n"
                         "SESSION_SEEDS = [123, 456, 789, 2026]\n",
                   "# Addendum 17, parts B and C (exploratory, frozen 2026-12-19): E0 and KD trained in FP32 in the deterministic\n"
                   "# setting of addendum 12, seed 123 only; the MobileCLIP-S0 probe is not trained here (see section 6c).\n"
                   f"ADD_ARMS = {F_ARMS!r}\n"
                   "RUN_PLAN = {123: list(ADD_ARMS)}\n"
                   "SESSION_SEEDS = [123]\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DR']]}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD']}\n", name)
        body = rep(body, "BLOCK = {'E0': 0, 'KD': 0, 'E0-D': 1, 'KD-D': 1, 'E0-DR': 1, 'KDL-G-D': 2, 'KDL-TA-D': 2, 'KD-CV-D': 3}\n",
                   "BLOCK = {'E0': 0, 'KD': 0, 'E0-F': 1, 'KD-F': 1}\n", name)
        body = rep(body, "# Addendum 12: blocks in order (E0-D/KD-D/E0-DR, then KDL-G-D/KDL-TA-D, then KD-CV-D), seed by seed inside a block,\n",
                   "# Addendum 17: E0-F then KD-F (seed 123),\n", name)
        body = rep(body, "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n",
                   "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n"
                   "# Addendum 17, part B: the registered E0 and KD recipes with FP32 training (no autocast, no grad scaler);\n"
                   "# validation and test scoring stay in fp16 like every other column.\n"
                   "ARMS['E0-F'] = dict(sbi=False, kd=False, gate='none', fp32=True)\n"
                   "ARMS['KD-F'] = dict(sbi=False, kd=True, gate='c', fp32=True)\n", name)
    elif name == 'student':
        body = rep(body, "    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)\n",
                   "    _amp = torch.float32 if cfg.get('fp32') else AMP_DTYPE          # addendum 17: FP32 training arms\n"
                   "    scaler = torch.amp.GradScaler('cuda', enabled=_amp == torch.float16)\n", name)
        body = rep(body, "                with torch.autocast('cuda', dtype=AMP_DTYPE):\n                    s_logit, s_proj = model(x)\n",
                   "                with torch.autocast('cuda', dtype=AMP_DTYPE, enabled=_amp != torch.float32):\n"
                   "                    s_logit, s_proj = model(x)\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum12'", "EXPERIMENT = 'BAKD-addendum17'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'E0-D': 26,", "T4_MIN = {'E0-F': 80, 'KD-F': 85, 'E0-D': 26,", name)
    elif name == 'preflight':
        body = rep(body, "    scaler = torch.amp.GradScaler('cuda', enabled=AMP_DTYPE == torch.float16)\n",
                   "    _amp = torch.float32 if cfg.get('fp32') else AMP_DTYPE          # addendum 17: FP32 training arms\n"
                   "    scaler = torch.amp.GradScaler('cuda', enabled=_amp == torch.float16)\n", name)
        body = rep(body, "        with torch.autocast('cuda', dtype=AMP_DTYPE):\n            s_logit, s_proj = m(x)\n",
                   "        with torch.autocast('cuda', dtype=AMP_DTYPE, enabled=_amp != torch.float32):\n"
                   "            s_logit, s_proj = m(x)\n", name)
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1d. Addendum 17: E0-F and KD-F are the registered recipes plus the FP32 flag; the probe; addendum 12 is finished.\n"
                   "need(ARMS['E0-F'] == dict(ARMS_BASE['E0'], fp32=True), 'E0-F is not the E0 recipe in FP32')\n"
                   "need(ARMS['KD-F'] == dict(ARMS_BASE['KD'], fp32=True), 'KD-F is not the KD recipe in FP32')\n"
                   "need(PROBE_DIAG['weights']['revision'] == MCLIP['revision'], 'MobileCLIP revision differs from the pinned one')\n"
                   "need(DRY_RUN or PROBE_DIAG['val_video_auc'] >= PROBE_VAL_FLOOR,\n"
                   "     f\"probe: FF++ val video AUROC {PROBE_DIAG['val_video_auc']:.3f} < {PROBE_VAL_FLOOR} (broken probe pipeline?)\")\n"
                   "need(PROBE_DIAG['eval_path_vs_cache_val']['corr'] > 0.99, 'probe: the evaluation path does not reproduce the cached logits')\n"
                   "def a12_run(arm, seed):\n"
                   "    c = sorted(p for p in (A12_WORK/'runs').glob(f'{arm}_s{seed}_*') if (p/'completed.json').is_file())\n"
                   "    if len(c) != 1:\n"
                   "        raise IOError(f'addendum 12, {arm} seed {seed}: expected one completed run, found {len(c)}')\n"
                   "    return c[0]\n"
                   "if not DRY_RUN:\n"
                   "    need((A12_WORK/'results_addendum12'/'provenance.json').is_file(), 'addendum 12 is not finished: run it first')\n"
                   "    for ds in TEST_SETS:\n"
                   "        f = A12_WORK/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'\n"
                   "        need(f.is_file(), f'addendum-12 predictions missing: {f}')\n"
                   "        if f.is_file():\n"
                   "            head = pd.read_csv(f, nrows=0).columns\n"
                   "            need(all(f'{a}#s{s}@{w}' in head for a in ('E0-D', 'KD-D') for s in (123, 456, 789, 2026)\n"
                   "                     for w in ('best', 'final')), f'{ds}: addendum-12 file lacks E0-D/KD-D columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS or c == 'MCLIP_probe' for c in head),\n"
                   "                 f'{ds}: already holds addendum-17 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((A12_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-12 held-out predictions missing: {name}')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n",
                   "    src = A12_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 + addendum-12 columns\n", name)
    elif name == 'eval':
        body = rep(body, "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n",
                   "MODEL_SIZE = {k: ARMS[k.split('@')[0].split('#')[0]].get('res', 224) for k in ALL_MODELS}\n"
                   "if not all('MCLIP_probe' in h for h in _have):     # addendum 17: the probe, once per set\n"
                   "    ALL_MODELS['MCLIP_probe'] = probe_model(); MODEL_SIZE['MCLIP_probe'] = MCLIP['size']\n", name)
        body = rep(body, "dict(train_provenance(c) if c != 'GenD_teacher' else", "dict(col_provenance(c) if c != 'GenD_teacher' else", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n",
                   "        base = pd.read_csv(A12_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 + addendum-12 columns\n", name)
        body = rep(body, "with_teacher = DRY_RUN\n",
                   "ho_new['MCLIP_probe'] = probe_model(); MODEL_SIZE['MCLIP_probe'] = MCLIP['size']     # addendum 17: probe on DFD and WildDF only\n"
                   "HO_ALL = dict(ho_new)\n"
                   "with_teacher = DRY_RUN\n", name)
        body = rep(body, "for name, info in LOCK['sets'].items():\n    out_csv = HO_DIR/f'{name}.csv.gz'\n",
                   "for name, info in LOCK['sets'].items():\n"
                   "    ho_new = {k: v for k, v in HO_ALL.items() if k != 'MCLIP_probe' or name in PROBE_COHORTS}\n"
                   "    out_csv = HO_DIR/f'{name}.csv.gz'\n", name)
        body = rep(body, "    meta = {c: dict(train_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE) for c in new_cols}\n",
                   "    meta = {c: dict(col_provenance(c), decode=DECODE_TAG, size=MODEL_SIZE[c], mode=MODE) for c in sorted(ho_new)}\n", name)
        body = rep(body, "ho_new.clear(); gc.collect(); torch.cuda.empty_cache()",
                   "ho_new.clear(); HO_ALL.clear(); gc.collect(); torch.cuda.empty_cache()", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM12_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM17_STATS, encoding='utf-8')", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD),\n"
                         "                    *(['--extra-heldout-dir', str(S6_HELDOUT)] if not DRY_RUN and S6_HELDOUT.is_dir() else [])]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD), '--part', 'fp32',\n"
                   "                    '--cost', str(WORK/'cost_addendum17.json')]", name)
        body = rep(body, "addendum12_stats_sha=hashlib.sha256(ADDENDUM12_STATS.encode()).hexdigest()",
                   "addendum17_stats_sha=hashlib.sha256(ADDENDUM17_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum12'", "RES_ADD = WORK/'results_addendum17'", name)
        body = rep(body, "teacher_assistant=TA_INFO,", "teacher_assistant=TA_INFO, probe=json.loads((WORK/'probe_diag.json').read_text(encoding='utf-8')),", name)
        body = rep(body, "print('ADDENDUM 12 COMPLETE ->', RES_ADD)", "print('ADDENDUM 17 (fp32, probe) COMPLETE ->', RES_ADD)", name)
    return body


def build_fp32(mode, filename, title):
    intro = ('This notebook runs parts B and C of the **exploratory** addendum 17 (`input/ideas/lightweight-negative-analysis-addendum-17.md`, '
             'frozen and committed before any run): E0 and KD trained in **FP32** on seed 123 in the deterministic setting of '
             'addendum 12 (arms E0-F and KD-F), and a **MobileCLIP-S0 linear probe** (frozen encoder + logistic head chosen on '
             'FF++ only; column `MCLIP_probe`) with its inference cost. **Addendum 12 must be finished first.** It reads '
             '`work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_addendum12` read-only and writes only to its own folder. '
             'Use a **T4 GPU** and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a17f-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'student'):
            order += [('md', 'a12_teachers', b12.A12_MD), ('code', 'a12_teachers', b12.A12_CODE),
                      ('md', 'a17_probe', A17_MD), ('code', 'a17_probe', A17_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM12_STATS = None\nADDENDUM17_STATS = {stats17!r}\n')
        if name == 'cost':
            body = COST_MD if kind == 'md' else COST_CODE
        elif kind == 'code' and name not in ('a12_teachers', 'a17_probe'):
            body = patch17f(name, b12.patch12(name, ba.patch(name, body)))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        add_cell(cells, kind, name, body, 'bakd-a17f')
    return write(cells, filename, mode, 'bakd-a17f', ('core', 'data', 'student', 'a12_teachers', 'a17_probe'))


if __name__ == '__main__':
    o1 = build_order('addendum17_order_dryrun', 'MobileNetV4_addendum17_order_dryrun.ipynb',
                     'DRY RUN of addendum 17, part A (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    o2 = build_order('addendum17_order', 'MobileNetV4_addendum17_order.ipynb',
                     'Addendum 17, part A — training order, arm first (exploratory)')
    assert o1 == o2
    f1 = build_fp32('addendum17_dryrun', 'MobileNetV4_addendum17_fp32_mclip_dryrun.ipynb',
                    'DRY RUN of addendum 17, parts B and C (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    f2 = build_fp32('addendum17', 'MobileNetV4_addendum17_fp32_mclip.ipynb',
                    'Addendum 17, parts B and C — FP32 training and a MobileCLIP-S0 linear probe (exploratory)')
    assert f1 == f2
