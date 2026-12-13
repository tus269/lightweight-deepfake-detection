# %% md stress_setup
### A. Stress test: checkpoints, frames and perturbations (addendum 14, part C)
Scoring only. Best-validation checkpoints of E0 and KD (session S1, `work/BAKD_eval`), EfficientNet-B0 ± KD (S2, `work/BAKD_addendum`) and MobileNetV3-Large ± KD (S5, `work/BAKD_addendum6`), seeds 123, 456, 789 and 2026, all read only. Frames: for each test video of Celeb-DF v2, DFDC and DFDC Preview, 8 of its 32 frozen frames (evenly spaced by name). Each frame is decoded at 224 px exactly as in the paper, perturbed, then normalised. The cell checks every input before anything is scored.

# %% code stress_setup
from PIL import ImageFilter
A6_WORK = ROOT/'work/BAKD_addendum6'          # addendum 6 (MobileNetV3-Large): read only
SOURCES = {'E0': EVAL_WORK, 'KD': EVAL_WORK, 'EffB0': ADD_WORK, 'EffB0-KD': ADD_WORK, 'MNV3': A6_WORK, 'MNV3-KD': A6_WORK}
ARCH_OF = {'E0': MODEL_NAME, 'KD': MODEL_NAME, 'EffB0': 'efficientnet_b0', 'EffB0-KD': 'efficientnet_b0',
           'MNV3': 'mobilenetv3_large_100', 'MNV3-KD': 'mobilenetv3_large_100'}
STRESS_ARMS = list(SOURCES)
STRESS_SEEDS = [123] if DRY_RUN else [123, 456, 789, 2026]
STRESS_SETS = ['CelebDFv2', 'DFDC', 'DFDCP']
FRAMES_PER_VIDEO = 8
CONDITIONS = {'clean': None,
              'jpeg90': ('jpeg', 90), 'jpeg70': ('jpeg', 70), 'jpeg50': ('jpeg', 50),
              'blur1': ('blur', 1), 'blur2': ('blur', 2), 'blur3': ('blur', 3),
              'noise5': ('noise', 5), 'noise10': ('noise', 10), 'noise20': ('noise', 20),
              'down2': ('down', 2), 'down3': ('down', 3), 'down4': ('down', 4)}
CLEAN_TOL = 0.01                              # max |p_clean - p_frozen| on the same frames and checkpoint
STRESS_DIR = WORK/'stress'; (STRESS_DIR/'parts').mkdir(parents=True, exist_ok=True)

def checkpoint(arm, seed):
    c = sorted(p for p in (SOURCES[arm]/'runs').glob(f'{arm}_s{seed}_*')
               if (p/'completed.json').is_file() and (p/'best.pt').is_file())
    if len(c) != 1:
        raise IOError(f'{arm} seed {seed}: expected one completed run in {SOURCES[arm]/"runs"}, found {len(c)}')
    info = json.loads((c[0]/'completed.json').read_text(encoding='utf-8'))
    if info.get('arm') != arm or int(info.get('seed', -1)) != seed:
        raise IOError(f'{c[0].name}: completed.json says arm {info.get("arm")}, seed {info.get("seed")}')
    return c[0]/'best.pt'

def frozen_file(arm, ds):
    return SOURCES[arm]/'eval'/FROZEN_CODE_SIG/f'{ds}.csv.gz'

def pick_frames(frame_list, k=FRAMES_PER_VIDEO):
    """For each video, k of its frozen frames at evenly spaced positions of the frames sorted by name."""
    keep = []
    for _, g in frame_list.groupby('video', sort=True):
        m = sorted(g.member)
        idx = np.unique(np.round(np.linspace(0, len(m) - 1, min(k, len(m)))).astype(int))
        keep += [m[i] for i in idx]
    return set(keep)

def perturb(arr, cond, member):
    """arr: 224x224x3 uint8 (PIL-bilinear decode of the paper). Returns a 224x224x3 uint8 array."""
    spec = CONDITIONS[cond]
    if spec is None:
        return arr
    kind, v = spec
    if kind == 'noise':
        rng = np.random.default_rng(int(digest(['a14-noise', member, v])[:15], 16))
        return np.clip(arr.astype(np.float32) + rng.normal(0, v, arr.shape), 0, 255).round().astype(np.uint8)
    im = Image.fromarray(arr)
    if kind == 'jpeg':
        b = io.BytesIO(); im.save(b, format='JPEG', quality=v); b.seek(0)
        im = Image.open(b).convert('RGB')
    elif kind == 'blur':
        im = im.filter(ImageFilter.GaussianBlur(radius=v))
    elif kind == 'down':
        s = im.size[0]
        im = im.resize((round(s / v),) * 2, Image.BILINEAR).resize((s, s), Image.BILINEAR)
    else:
        raise ValueError(cond)
    return np.asarray(im)

# ---- pre-flight: every checkpoint, every frozen column, the frame lists and the archives ----
problems = []
CKPT = {}
for a in STRESS_ARMS:
    for s in STRESS_SEEDS:
        try:
            CKPT[f'{a}#s{s}@best'] = (checkpoint(a, s), ARCH_OF[a])
        except Exception as e:
            problems.append(str(e))
for ds in STRESS_SETS:
    for a in STRESS_ARMS:
        f = frozen_file(a, ds)
        if not f.is_file():
            problems.append(f'frozen predictions missing: {f}'); continue
        head = pd.read_csv(f, nrows=0).columns
        problems += [f'{f}: no column {a}#s{s}@best' for s in STRESS_SEEDS if f'{a}#s{s}@best' not in head]
    if not ARCHIVES[ds].is_file():
        problems.append(f'archive missing: {ARCHIVES[ds]}')
need_gpu = DRY_RUN or 'T4' in ENV['gpu']
if not need_gpu:
    problems.append(f"GPU is {ENV['gpu']}: run the stress test on a Tesla T4 (the frozen predictions were scored on a T4)")
if problems:
    raise RuntimeError('PRE-FLIGHT FAILED:\n- ' + '\n- '.join(problems))
print(f'PRE-FLIGHT OK: {len(CKPT)} checkpoints, {len(STRESS_SETS)} sets, {len(CONDITIONS)} conditions')

# %% md stress_score
### B. Score every checkpoint under every condition
Per set, the frames are read in archive order in chunks of 4096; each chunk is saved to `stress/parts/` so a lost session resumes. The clean predictions must match the frozen 32-frame predictions of the same checkpoints on the same frames (|Δp| < 0.01), otherwise the notebook stops.

# %% code stress_score
def stress_decoded(zpath, rows):
    """Like decoded(): bytes read sequentially by offset, decode + 224 px PIL-bilinear resize + every perturbation in
    parallel. Yields (i, {condition: 224x224x3 uint8})."""
    def work(i, img_b, member):
        with Image.open(io.BytesIO(img_b)) as im:
            arr = np.asarray(im.convert('RGB').resize((224, 224), Image.BILINEAR))
        return i, {c: perturb(arr, c, member) for c in CONDITIONS}
    with zipfile.ZipFile(zpath) as z, ThreadPoolExecutor(CFG['decode_threads']) as pool:
        order = sorted(range(len(rows)), key=lambda i: z.getinfo(rows[i]['member']).header_offset)
        for s in range(0, len(order), 256):
            futs = [pool.submit(work, i, z.read(rows[i]['member']), rows[i]['member']) for i in order[s:s + 256]]
            for f in futs:
                yield f.result()

def load_models():
    return {name: Deploy(torch.load(p, map_location='cpu', weights_only=True), arch).to(DEVICE)
                  .to(memory_format=torch.channels_last).eval() for name, (p, arch) in CKPT.items()}

@torch.inference_mode()
def score_conditions(batch, models):
    """batch: {condition: uint8 N,224,224,3} -> {f'{model}|{condition}': probabilities}."""
    out = {}
    with torch.autocast('cuda', dtype=AMP_DTYPE):
        for c, x in batch.items():
            v = gpu_view(np.ascontiguousarray(x.transpose(0, 3, 1, 2)), False, size=224)
            for name, m in models.items():
                out[f'{name}|{c}'] = m(v).float().sigmoid().cpu().numpy()
    return out

MODELS = None
STRESS_INFO = {}
t0 = time.time()
for ds in STRESS_SETS:
    out_csv = STRESS_DIR/f'{ds}.csv.gz'
    cols = [f'{n}|{c}' for n in CKPT for c in CONDITIONS]
    if out_csv.is_file() and set(cols) <= set(pd.read_csv(out_csv, nrows=0).columns):
        print('SKIP (scored)', ds); continue
    base = pd.read_csv(frozen_file('E0', ds), usecols=['member', 'video', 'label'])
    keep = pick_frames(base)
    if DRY_RUN:                                   # a few videos per class only (pipeline check)
        vids = set()
        for lab in (0, 1):
            vids |= set(sorted(base[base.label == lab].video.unique())[:4])
        keep = set(base[base.member.isin(keep) & base.video.isin(vids)].member)
    frame = base[base.member.isin(keep)].reset_index(drop=True)
    rows = frame[['member']].to_dict('records')
    preds = {c: np.full(len(rows), np.nan, dtype=np.float32) for c in cols}
    zp = stage_zip(ds)
    chunks = [list(range(i, min(i + 4096, len(rows)))) for i in range(0, len(rows), 4096)]
    for k, idxs in enumerate(chunks):
        part = STRESS_DIR/'parts'/f'{ds}__{k:03d}.npz'
        if part.is_file():
            with np.load(part) as z_:
                if list(z_['cols']) == cols and list(z_['members']) == [rows[i]['member'] for i in idxs]:
                    for j, c in enumerate(cols):
                        preds[c][idxs] = z_['pred'][:, j]
                    continue
        if MODELS is None:
            MODELS = load_models()
        sub = [rows[i] for i in idxs]
        buf_i, buf_x = [], []
        def flush():
            if buf_i:
                out = score_conditions({c: np.stack([a[c] for a in buf_x]) for c in CONDITIONS}, MODELS)
                for c, v in out.items():
                    preds[c][[idxs[j] for j in buf_i]] = v
                buf_i.clear(); buf_x.clear()
        for j, arrs in tqdm(stress_decoded(zp, sub), total=len(sub), desc=f'{ds} chunk {k + 1}/{len(chunks)}', mininterval=30):
            buf_i.append(j); buf_x.append(arrs)
            if len(buf_i) == 128:
                flush()
        flush()
        arr_p = np.stack([preds[c][idxs] for c in cols], 1)
        assert np.isfinite(arr_p).all(), f'{ds} chunk {k}: some frames were not scored'
        np.savez(LOCAL/'stress_part.npz', pred=arr_p, cols=np.array(cols), members=np.array([r['member'] for r in sub]))
        copy_atomic(LOCAL/'stress_part.npz', part)
    out = frame.assign(**preds)
    # clean predictions against the frozen 32-frame predictions of the same checkpoints on the same frames
    check = {}
    for a in STRESS_ARMS:
        fz = pd.read_csv(frozen_file(a, ds), usecols=['member', *[f'{a}#s{s}@best' for s in STRESS_SEEDS]]).set_index('member')
        for s in STRESS_SEEDS:
            n = f'{a}#s{s}@best'
            check[n] = float(np.abs(out[f'{n}|clean'].to_numpy(float) - fz.loc[out.member, n].to_numpy(float)).max())
    bad = {n: d for n, d in check.items() if not d < CLEAN_TOL}
    if bad:
        raise RuntimeError(f'{ds}: clean predictions differ from the frozen ones (max |dp|): {bad}')
    out.to_csv(LOCAL/f'stress_{ds}.csv.gz', index=False); copy_atomic(LOCAL/f'stress_{ds}.csv.gz', out_csv)
    STRESS_INFO[ds] = dict(frames=len(out), videos=int(out.video.nunique()), clean_max_abs_diff=check)
    atomic_json(STRESS_DIR/f'{ds}.meta.json', dict(STRESS_INFO[ds], checkpoints={n: str(p.relative_to(ROOT)) for n, (p, _) in CKPT.items()},
                                                   conditions=CONDITIONS, decode='PIL-bilinear-224 then perturbation',
                                                   gpu=ENV['gpu'], amp=str(AMP_DTYPE), mode=MODE))
    release_zip(ds)
    print(f'{ds}: {len(out)} frames scored; clean vs frozen max |dp| = {max(check.values()):.2e}')
STRESS_MIN = (time.time() - t0) / 60
print(f'Stress scoring done in {STRESS_MIN:.1f} min')

# %% md stress_stats
### C. Statistics (exploratory, pre-specified in `lightweight-negative-analysis-addendum-14.md`)
Runs the embedded `addendum14_stress_stats.py` (tested on synthetic data) on `stress/`; writes `results_addendum14_stress/`.

# %% code stress_stats
import subprocess
RES = WORK/'results_addendum14_stress'; RES.mkdir(parents=True, exist_ok=True)
(LOCAL/'addendum14_stress_stats.py').write_text(STRESS_STATS, encoding='utf-8')
r = subprocess.run([sys.executable, str(LOCAL/'addendum14_stress_stats.py'), '--stress-dir', str(STRESS_DIR), '--out', str(RES)],
                   capture_output=True, text=True)
print(r.stdout[-8000:]); print(r.stderr[-3000:])
if r.returncode != 0:
    raise RuntimeError('addendum14_stress_stats.py failed — see stderr above')
atomic_json(RES/'provenance.json', dict(stress_stats_sha=hashlib.sha256(STRESS_STATS.encode()).hexdigest(),
                                        stress_cells_sha=STRESS_CELLS_SHA, env=ENV, mode=MODE,
                                        checkpoints={n: dict(path=str(p.relative_to(ROOT)), sha256=file_hash(p))
                                                     for n, (p, _) in CKPT.items()},
                                        sets={ds: json.loads((STRESS_DIR/f'{ds}.meta.json').read_text(encoding='utf-8'))
                                              for ds in STRESS_SETS}))
print('ADDENDUM 14 (stress test) COMPLETE ->', RES)
