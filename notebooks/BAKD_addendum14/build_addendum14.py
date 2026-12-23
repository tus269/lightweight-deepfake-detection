"""Build the addendum-14 notebooks (input/ideas/lightweight-negative-analysis-addendum-14.md), each with a dry-run twin:
  MobileNetV4_addendum14_controls{,_dryrun}.ipynb — part A: SHUF-D, LS-D and E0-DX in the deterministic setting of
      addendum 12 (built on build_addendum12.py: the same patches, then the part-A patches below), work/BAKD_addendum14
  MobileNetV4_addendum14_session{,_dryrun}.ipynb  — part B: E0-N and KD-N, one more standard session (built on the
      addendum-1 builder like addendum 7), work/BAKD_addendum14_session
  MobileNetV4_addendum14_stress{,_dryrun}.ipynb   — part C: perturbation stress test of existing checkpoints, scoring
      only (setup/utils/core/student cells of the addendum-1 builder + stress_cells.py), work/BAKD_addendum14_stress
Every patch is asserted. The notebooks read work/BAKD_eval, work/BAKD_addendum, work/BAKD_addendum6 and
work/BAKD_addendum12 read only. No new weights or data.
"""
import ast, hashlib, importlib.util
from pathlib import Path
import nbformat as nb

here = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('build_addendum12', here.parent/'BAKD_addendum12/build_addendum12.py')
b12 = importlib.util.module_from_spec(spec); spec.loader.exec_module(b12)
ba = b12.ba
rep = ba.rep
stats14 = (here/'addendum14_stats.py').read_text(encoding='utf-8')
stress_stats = (here/'addendum14_stress_stats.py').read_text(encoding='utf-8')
stress_cells = ba.cells_from((here/'stress_cells.py').read_text(encoding='utf-8'))
SEEDS = (123, 456, 789, 2026)
A_ARMS = ['E0-DX', 'SHUF-D', 'LS-D']
B_ARMS = ['E0-N', 'KD-N']

# ------------------------------------------------------------------ part A: controls (deterministic) ----------------
A14_MD = ('### 6c. Shuffled teacher (addendum 14)\n'
          'For each seed of SHUF-D, one fixed permutation (generator seeded by the run seed) reassigns the cached GenD logits '
          'among training frames of the same label and kind. The multiset of logits in every group is unchanged, so the gate '
          'passes the same number of frames; only the link between a frame and its own teacher logit is removed. The cell '
          'checks both properties and writes `teacher_shuf_diag.json`.')

A14_CODE = r'''# ---- addendum 14: GenD logits shuffled within (label, kind) groups, one fixed permutation per seed ----
def shuffled_logits(t_logit, y, kind, seed):
    rng = np.random.default_rng([seed, 14])
    z = t_logit.clone()
    groups = []
    for lab in np.unique(y):
        for k in np.unique(kind):
            g = np.flatnonzero((y == lab) & (kind == k))
            if len(g):
                groups.append(g)
                z[torch.from_numpy(g)] = t_logit[torch.from_numpy(g[rng.permutation(len(g))])]
    return z, groups

SHUF_SEEDS = sorted({s for s, a in RUNS if ARMS[a].get('t_key') == 't_logit_shuf'})
SHUF_DIAG = {}
_yt, _kt = torch.from_numpy(TRAIN['y']), torch.from_numpy(TRAIN['kind'])
_cov = lambda z, m: float(kd_gate(z[m], _yt[m], _kt[m], 'c', CFG['loss']['tau'], 1.0).float().mean())
for seed in SHUF_SEEDS:
    z, groups = shuffled_logits(TRAIN['t_logit'], TRAIN['y'], TRAIN['kind'], seed)
    TRAIN[f't_logit_shuf_s{seed}'] = z
    orig = TRAIN['t_logit']
    nosbi = torch.from_numpy(TRAIN['kind'] != KIND_SBI)
    SHUF_DIAG[seed] = dict(
        within_group_multisets_equal=all(torch.equal(torch.sort(z[torch.from_numpy(g)]).values,
                                                     torch.sort(orig[torch.from_numpy(g)]).values) for g in groups),
        group_sizes={f'label{int(TRAIN["y"][g[0]])}_kind{int(TRAIN["kind"][g[0]])}': int(len(g)) for g in groups},
        frames_changed=float((z != orig).float().mean()),
        corr_with_original=float(np.corrcoef(z.numpy(), orig.numpy())[0, 1]),
        corr_with_original_within_real=float(np.corrcoef(z.numpy()[TRAIN['y'] == 0], orig.numpy()[TRAIN['y'] == 0])[0, 1]),
        gate_c_coverage_shuffled=_cov(z, nosbi), gate_c_coverage_original=_cov(orig, nosbi),
        sha256=hashlib.sha256(z.numpy().tobytes()).hexdigest())
atomic_json(WORK/'teacher_shuf_diag.json', {str(k): v for k, v in SHUF_DIAG.items()})
print(json.dumps(SHUF_DIAG, indent=1)[:2000])
'''


def patch_a(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum12_dryrun' if DRY_RUN else 'work/BAKD_addendum12')",
                   "WORK = ROOT / ('work/BAKD_addendum14_dryrun' if DRY_RUN else 'work/BAKD_addendum14')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum12_dryrun' if DRY_RUN else '/content/bakd_addendum12')",
                   "LOCAL = Path('/content/bakd_addendum14_dryrun' if DRY_RUN else '/content/bakd_addendum14')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum12_dryrun'", "DRY_RUN = MODE == 'addendum14_dryrun'", name)
        body = rep(body, "os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # addendum 12: deterministic cuBLAS\n",
                   "os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'   # addendum 12/14: deterministic cuBLAS\n", name)
        body = rep(body, "S6_HELDOUT = ROOT / 'work/BAKD_addendum7/heldout'   # session S6 held-out predictions (addendum 7): read only, optional\n",
                   "A12_WORK = ROOT / 'work/BAKD_addendum12'     # addendum 12 (deterministic session): read only, must be finished\n", name)
        body = rep(body, "# Addendum 12 (exploratory, pre-specified 2026-12-12): deterministic session; teacher assistant; consistent view.\n"
                         "ADD_ARMS = ['E0-D', 'KD-D', 'E0-DR', 'KDL-G-D', 'KDL-TA-D', 'KD-CV-D']\n"
                         "RUN_PLAN = {s: [a for a in ADD_ARMS if a != 'E0-DR' or s == 123] for s in (123, 456, 789, 2026)}\n",
                   "# Addendum 14, part A (exploratory, pre-specified 2026-12-14): controls in the deterministic setting of addendum 12.\n"
                   f"ADD_ARMS = {A_ARMS!r}\n"
                   f"RUN_PLAN = {{s: [a for a in ADD_ARMS if a != 'E0-DX' or s == 123] for s in {SEEDS!r}}}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DR']]}\n",
                   "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS], 456: ['E0', 'KD', *[a for a in ADD_ARMS if a != 'E0-DX']]}\n", name)
        body = rep(body, "BLOCK = {'E0': 0, 'KD': 0, 'E0-D': 1, 'KD-D': 1, 'E0-DR': 1, 'KDL-G-D': 2, 'KDL-TA-D': 2, 'KD-CV-D': 3}\n",
                   "BLOCK = {'E0': 0, 'KD': 0, 'E0-DX': 1, 'SHUF-D': 2, 'LS-D': 2}\n", name)
        body = rep(body, "# Addendum 12: blocks in order (E0-D/KD-D/E0-DR, then KDL-G-D/KDL-TA-D, then KD-CV-D), seed by seed inside a block,\n",
                   "# Addendum 14: E0-DX first (the determinism check across notebooks), then SHUF-D and LS-D seed by seed,\n", name)
        body = rep(body, "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n",
                   "ARMS['KD-CV-D'] = dict(sbi=False, kd=True, gate='c', online=True)\n"
                   "# Addendum 14, part A. E0-DX repeats addendum 12's E0-D on seed 123 (determinism across notebooks); SHUF-D is\n"
                   "# KDL-G-D with the GenD logits shuffled within (label, kind) groups; LS-D is label smoothing 0.1 without a teacher.\n"
                   "ARMS['E0-DX'] = dict(sbi=False, kd=False, gate='none')\n"
                   "ARMS['SHUF-D'] = dict(sbi=False, kd=True, gate='c', loss=dict(beta=0.0), t_key='t_logit_shuf')\n"
                   "ARMS['LS-D'] = dict(sbi=False, kd=False, gate='none', ls=0.1)\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum12'", "EXPERIMENT = 'BAKD-addendum14'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'E0-D': 26,", "T4_MIN = {'E0-DX': 26, 'SHUF-D': 28, 'LS-D': 26, 'E0-D': 26,", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1d. Addendum 14: the arms differ only as pre-specified; the shuffled teacher; addendum 12 is finished.\n"
                   "need(ARMS.get('E0-DX', ARMS_BASE['E0']) == ARMS_BASE['E0'], 'E0-DX is not the E0 recipe')\n"
                   "if 'LS-D' in ARMS:\n"
                   "    need(ARMS['LS-D'] == dict(ARMS_BASE['E0'], ls=0.1), 'LS-D is not E0 with label smoothing 0.1')\n"
                   "if 'SHUF-D' in ARMS:\n"
                   "    need(ARMS['SHUF-D'] == dict(ARMS_BASE['KD'], loss=dict(beta=0.0), t_key='t_logit_shuf'),\n"
                   "         'SHUF-D differs from KDL-G-D in more than the shuffled teacher')\n"
                   "for _s in SHUF_SEEDS:\n"
                   "    _d = SHUF_DIAG[_s]\n"
                   "    need(_d['within_group_multisets_equal'], f'seed {_s}: shuffling changed a group multiset')\n"
                   "    need(_d['gate_c_coverage_shuffled'] == _d['gate_c_coverage_original'], f'seed {_s}: gate coverage changed')\n"
                   "    need(DRY_RUN or _d['frames_changed'] > 0.9, f\"seed {_s}: only {_d['frames_changed']:.2f} of the logits moved\")\n"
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
                   "            need(all(f'{a}#s{s}@{w}' in head for a in ('E0-D', 'KD-D', 'KDL-G-D') for s in (123, 456, 789, 2026)\n"
                   "                     for w in ('best', 'final')), f'{ds}: addendum-12 file lacks E0-D/KD-D/KDL-G-D columns')\n"
                   "            need(not any(c.split('#')[0] in ADD_ARMS for c in head), f'{ds}: already holds addendum-14 columns')\n"
                   "    for name in json.loads((EVAL_WORK/'heldout_lock.json').read_text(encoding='utf-8'))['sets']:\n"
                   "        need((A12_WORK/'heldout'/f'{name}.csv.gz').is_file(), f'addendum-12 held-out predictions missing: {name}')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'seed_eval':
        body = rep(body, "    src = ADD_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 columns\n",
                   "    src = A12_WORK/'eval'/FROZEN_CODE_SIG          # paper + addendum-1 + addendum-12 columns\n", name)
    elif name == 'heldout_add':
        body = rep(body, "        base = pd.read_csv(ADD_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 columns\n",
                   "        base = pd.read_csv(A12_WORK/'heldout'/f'{name}.csv.gz')     # paper + addendum-1 + addendum-12 columns\n", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM12_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM14_STATS, encoding='utf-8')", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD),\n"
                         "                    *(['--extra-heldout-dir', str(S6_HELDOUT)] if not DRY_RUN and S6_HELDOUT.is_dir() else [])]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD), '--part', 'controls']", name)
        body = rep(body, "addendum12_stats_sha=hashlib.sha256(ADDENDUM12_STATS.encode()).hexdigest()",
                   "addendum14_stats_sha=hashlib.sha256(ADDENDUM14_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum12'", "RES_ADD = WORK/'results_addendum14'", name)
        body = rep(body, "    print('replicate E0-DR vs E0-D (seed 123), identical checkpoints:', {w: d['identical'] for w, d in DETERMINISM['replicate_s123'].items()})\n",
                   "    print('replicate E0-DR vs E0-D (seed 123), identical checkpoints:', {w: d['identical'] for w, d in DETERMINISM['replicate_s123'].items()})\n"
                   "# addendum 14: E0-DX here against E0-D of the addendum-12 notebook (seed 123)\n"
                   "if (123, 'E0-DX') in RUNS and not DRY_RUN:\n"
                   "    _ref = a12_run('E0-D', 123)\n"
                   "    DETERMINISM['cross_notebook_s123'] = {w: dict(A12_E0_D=file_hash(_ref/f'{w}.pt'), E0_DX=file_hash(run_dir('E0-DX', 123)/f'{w}.pt'))\n"
                   "                                          for w in ('best', 'final')}\n"
                   "    for w, d in DETERMINISM['cross_notebook_s123'].items():\n"
                   "        d['identical'] = d['A12_E0_D'] == d['E0_DX']\n"
                   "    DETERMINISM['a12_gpus'] = sorted({json.loads(l)['gpu'] for l in (_ref/'sessions.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()})\n"
                   "    print('E0-DX vs addendum-12 E0-D (seed 123), identical checkpoints:',\n"
                   "          {w: d['identical'] for w, d in DETERMINISM['cross_notebook_s123'].items()})\n", name)
        body = rep(body, "teacher_assistant=TA_INFO,", "teacher_assistant=TA_INFO, shuffled_teacher=SHUF_DIAG,", name)
        body = rep(body, "print('ADDENDUM 12 COMPLETE ->', RES_ADD)", "print('ADDENDUM 14 (controls) COMPLETE ->', RES_ADD)", name)
    return body


def a12_code_for_a14():
    """Addendum-12 teacher cell with the seed-matched key extended to the shuffled teacher."""
    return rep(b12.A12_CODE, "    return f'{k}_s{seed}' if k == 't_logit_ta' else k\n",
               "    return f'{k}_s{seed}' if k in ('t_logit_ta', 't_logit_shuf') else k      # addendum 14: shuffled teacher\n",
               'a12_teachers')


def build_controls(mode, filename, title):
    intro = ('This notebook runs part A of the **exploratory** addendum 14 (`input/ideas/lightweight-negative-analysis-addendum-14.md`, '
             'committed before any run) in the deterministic setting of addendum 12: logit-only KD from GenD logits shuffled '
             'within (label, kind) groups (SHUF-D), label smoothing without a teacher (LS-D), and a repeat of addendum 12\'s E0-D '
             'on seed 123 (E0-DX); seeds 123, 456, 789 and 2026. **Addendum 12 must be finished first.** It reads '
             '`work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_addendum12` read-only and writes only to its own folder. '
             'Use a **T4 GPU** and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a14a-00-title'
    order = []
    for kind, name, body in ba.cells_from(ba.src):
        if name not in ba.KEEP:
            continue
        if (kind, name) == ('md', 'run'):
            order += [x for x in ba.add if x[1] == 'preflight']
        order.append((kind, name, body))
        if (kind, name) == ('code', 'student'):
            order += [('md', 'a12_teachers', b12.A12_MD), ('code', 'a12_teachers', a12_code_for_a14()),
                      ('md', 'a14_shuffle', A14_MD), ('code', 'a14_shuffle', A14_CODE)]
        if (kind, name) == ('code', 'run'):
            order += [x for x in ba.add if x[1] == 'seed_eval']
    order += [x for x in ba.add if x[1] not in ('seed_eval', 'preflight')]
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        body = body.replace('# STAGE_HELPERS_INSERTED_BY_BUILDER',
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM12_STATS = None\nADDENDUM14_STATS = {stats14!r}\n')
        if name == 'cost':
            body = ('### 10b. Inference cost\nNot measured in addendum 14 (the student network is unchanged).'
                    if kind == 'md' else 'COST = {}   # addendum 14: no cost measurement (unchanged student network)')
        elif kind == 'code' and name not in ('a12_teachers', 'a14_shuffle'):
            body = patch_a(name, b12.patch12(name, ba.patch(name, body)))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a14a-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    return finish(cells, filename, mode, ('core', 'data', 'student', 'a12_teachers', 'a14_shuffle'))


# ------------------------------------------------------------------ part B: one more standard session ----------------
def patch_b(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum14_session_dryrun' if DRY_RUN else 'work/BAKD_addendum14_session')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum14s_dryrun' if DRY_RUN else '/content/bakd_addendum14s')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum14_session_dryrun'", name)
        body = rep(body, "ADD_ARMS = ['KD-logit', 'KD-feat', 'KD-nogate', 'LS', 'EffB0', 'EffB0-KD']\n"
                         "RUN_PLAN = {s: list(ADD_ARMS) for s in (123, 456, 789, 2026)}\n"
                         "RUN_PLAN[2026] += ['SBI', 'DEG', 'RES320']          # fourth seed for the 3-seed arms\n",
                   "# Addendum 14, part B (exploratory, pre-specified 2026-12-14): the registered E0 and KD recipes in one more\n"
                   "# standard (non-deterministic) session, under new arm names so that the paper columns stay untouched.\n"
                   f"ADD_ARMS = {B_ARMS!r}\n"
                   f"RUN_PLAN = {{s: list(ADD_ARMS) for s in {SEEDS!r}}}\n", name)
        body = rep(body, "    RUN_PLAN = {123: ['E0', 'KD', *ADD_ARMS, 'SBI'], 456: ['E0', 'KD', *ADD_ARMS, 'SBI']}\n",
                   "    RUN_PLAN = {123: list(ADD_ARMS), 456: list(ADD_ARMS)}\n", name)
        body = rep(body, "PRIORITY = ['E0', 'KD', 'LS', 'EffB0', 'EffB0-KD', 'KD-logit', 'KD-feat', 'SBI', 'DEG', 'RES320', 'KD-nogate']\n",
                   "PRIORITY = ['E0-N', 'KD-N']      # addendum 14: seed by seed, E0-N then KD-N (a session cut short leaves pairs)\n", name)
        body = rep(body, "RUNS = sorted(RUNS, key=lambda r: (PRIORITY.index(r[1]), r[0]))\n",
                   "RUNS = sorted(RUNS, key=lambda r: (r[0], PRIORITY.index(r[1])))\n", name)
        body = rep(body, "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n",
                   "ARMS['EffB0-KD'] = dict(sbi=False, kd=True, gate='c', model='efficientnet_b0')\n"
                   "ARMS['E0-N'] = dict(sbi=False, kd=False, gate='none')      # addendum 14: = E0\n"
                   "ARMS['KD-N'] = dict(sbi=False, kd=True, gate='c')          # addendum 14: = KD\n", name)
    elif name == 'mlflow':
        body = rep(body, "EXPERIMENT = 'BAKD-addendum'", "EXPERIMENT = 'BAKD-addendum14-session'", name)
    elif name == 'run':
        body = rep(body, "T4_MIN = {'KD-logit': 23,", "T4_MIN = {'E0-N': 18, 'KD-N': 20, 'KD-logit': 23,", name)
    elif name == 'eval':
        body = rep(body, "    for which in (('best', 'final') if seed == 42 else ('best',)):",
                   "    for which in (('best', 'final') if seed == 42 or arm in ADD_ARMS else ('best',)):", name)
    elif name == 'preflight':
        body = rep(body, "# 2. Pinned EfficientNet-b0 weights",
                   "# 1b. Addendum 14, part B: the two arms are the registered recipes.\n"
                   "need(ARMS['E0-N'] == ARMS_BASE['E0'] and ARMS['KD-N'] == ARMS_BASE['KD'], 'E0-N/KD-N differ from E0/KD')\n"
                   "# 2. Pinned EfficientNet-b0 weights", name)
    elif name == 'stats_add':
        body = rep(body, "(LOCAL/'addendum_stats.py').write_text(ADDENDUM_STATS, encoding='utf-8')",
                   "(LOCAL/'addendum_stats.py').write_text(ADDENDUM14_STATS, encoding='utf-8')", name)
        body = rep(body, "addendum_stats_sha=hashlib.sha256(ADDENDUM_STATS.encode()).hexdigest()",
                   "addendum14_stats_sha=hashlib.sha256(ADDENDUM14_STATS.encode()).hexdigest()", name)
        body = rep(body, "RES_ADD = WORK/'results_addendum'", "RES_ADD = WORK/'results_addendum14_session'", name)
        body = rep(body, "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD)]",
                   "'--heldout-dir', str(HO_DIR), '--out', str(RES_ADD), '--part', 'session']", name)
        body = rep(body, "                                            cost=COST, training_order=",
                   "                                            training_order=", name)
        body = rep(body, "print('ADDENDUM COMPLETE ->', RES_ADD)", "print('ADDENDUM 14 (session) COMPLETE ->', RES_ADD)", name)
    return body


def build_session(mode, filename, title):
    intro = ('This notebook runs part B of the **exploratory** addendum 14 (`input/ideas/lightweight-negative-analysis-addendum-14.md`, '
             'committed before any run): the registered E0 and KD recipes, seeds 123, 456, 789 and 2026, in one more standard '
             'training session (arms E0-N and KD-N). It reads `work/BAKD_eval` and `work/BAKD_addendum` read-only and writes '
             'only to its own folder. Use a T4 GPU and **Run all**; every stage resumes after a lost session.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a14b-00-title'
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
                            ba.helpers + f'\nADDENDUM_STATS = None\nADDENDUM14_STATS = {stats14!r}\n')
        if kind == 'code':
            body = patch_b(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a14b-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    return finish(cells, filename, mode, ('core', 'data', 'student'))


# ------------------------------------------------------------------ part C: stress test (scoring only) ---------------
def patch_c(name, body):
    if name == 'setup':
        body = rep(body, "WORK = ROOT / ('work/BAKD_addendum_dryrun' if DRY_RUN else 'work/BAKD_addendum')",
                   "WORK = ROOT / ('work/BAKD_addendum14_stress_dryrun' if DRY_RUN else 'work/BAKD_addendum14_stress')", name)
        body = rep(body, "LOCAL = Path('/content/bakd_addendum_dryrun' if DRY_RUN else '/content/bakd_addendum')",
                   "LOCAL = Path('/content/bakd_addendum14c_dryrun' if DRY_RUN else '/content/bakd_addendum14c')", name)
        body = rep(body, "DRY_RUN = MODE == 'addendum_dryrun'", "DRY_RUN = MODE == 'addendum14_stress_dryrun'", name)
        body = rep(body, "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n",
                   "EVAL_WORK = ROOT / 'work/BAKD_eval'          # frozen paper run: read only\n"
                   "ADD_WORK = ROOT / 'work/BAKD_addendum'       # addendum 1 (EfficientNet-B0 runs and predictions): read only\n", name)
    return body


DEV1_NOTE = here.parent.parent/'input/ideas/lightweight-negative-analysis-addendum-14-deviation-1.md'
if not DEV1_NOTE.is_file():                                # release layout
    DEV1_NOTE = here.parent.parent/'preregistration'/DEV1_NOTE.name


def patch_dev1(name, body):
    """Deviation 1 of part C (input/ideas/lightweight-negative-analysis-addendum-14-deviation-1.md): tolerance 0.02,
    and the mean and 99th percentile of the clean-vs-frozen difference are recorded. Nothing else changes."""
    note_sha = hashlib.sha256(DEV1_NOTE.read_bytes()).hexdigest()
    if name == 'stress_setup':
        body = rep(body, "CLEAN_TOL = 0.01                              # max |p_clean - p_frozen| on the same frames and checkpoint\n",
                   "CLEAN_TOL = 0.02                              # DEVIATION 1 (locked value 0.01): max |p_clean - p_frozen|\n"
                   f"DEVIATION = dict(id='addendum14-C-deviation-1', note='input/ideas/{DEV1_NOTE.name}',\n"
                   f"                 note_sha256={note_sha!r}, clean_tol_locked=0.01, clean_tol_used=0.02)\n", name)
    if name == 'stress_score':
        body = rep(body, "    check = {}\n", "    check = {}; check_detail = {}\n", name)
        body = rep(body, "            check[n] = float(np.abs(out[f'{n}|clean'].to_numpy(float) - fz.loc[out.member, n].to_numpy(float)).max())\n",
                   "            d_ = np.abs(out[f'{n}|clean'].to_numpy(float) - fz.loc[out.member, n].to_numpy(float))\n"
                   "            check[n] = float(d_.max())\n"
                   "            check_detail[n] = dict(max=float(d_.max()), mean=float(d_.mean()), p99=float(np.quantile(d_, 0.99)))\n", name)
        body = rep(body, "clean_max_abs_diff=check)\n", "clean_max_abs_diff=check,\n"
                   "                           clean_abs_diff=check_detail, deviation=DEVIATION)\n", name)
    if name == 'stress_stats':
        body = rep(body, "stress_cells_sha=STRESS_CELLS_SHA, env=ENV, mode=MODE,",
                   "stress_cells_sha=STRESS_CELLS_SHA, deviation=DEVIATION, env=ENV, mode=MODE,", name)
    return body


def build_stress(mode, filename, title, deviation=False):
    intro = ('This notebook runs part C of the **exploratory** addendum 14 (`input/ideas/lightweight-negative-analysis-addendum-14.md`, '
             'committed before any run): a perturbation stress test (JPEG, blur, noise, down-sampling) of existing best-validation '
             'checkpoints — E0 and KD (S1), EfficientNet-B0 ± KD (S2), MobileNetV3-Large ± KD (S5) — on Celeb-DF v2, DFDC and '
             'DFDC Preview. **No training.** It reads `work/BAKD_eval`, `work/BAKD_addendum` and `work/BAKD_addendum6` '
             'read-only and writes only to its own folder. Use a T4 GPU and **Run all**; scoring resumes after a lost session.')
    if deviation:
        intro += ('\n\n**Deviation 1** (`input/ideas/lightweight-negative-analysis-addendum-14-deviation-1.md`, written '
                  'before any stress result was seen): the clean-vs-frozen tolerance is 0.02 instead of the locked 0.01, and '
                  'the mean and 99th percentile of the difference are recorded. Same folder: saved sets and chunks are reused.')
    cells = [nb.v4.new_markdown_cell(f'# {title}\n\n{intro}')]
    cells[0].id = 'bakd-a14c-00-title'
    order = [x for x in ba.cells_from(ba.src) if x[1] in ('setup', 'utils', 'core', 'student')] + stress_cells
    sha = hashlib.sha256((here/'stress_cells.py').read_bytes()).hexdigest()
    for kind, name, body in order:
        body = body.replace('# CORE_INSERTED_BY_BUILDER', ba.core.strip())
        body = body.replace('# STATS_SCRIPTS_INSERTED_BY_BUILDER', 'STATS_SCRIPTS = {}   # not used by the addendum')
        if kind == 'code' and name in ('setup', 'utils', 'core', 'student'):
            body = patch_c(name, ba.patch(name, body))
            if name == 'setup':
                body = rep(body, "MODE = 'full'", f"MODE = {mode!r}", name)
                body += f"\nSTRESS_STATS = {stress_stats!r}\nSTRESS_CELLS_SHA = {sha!r}   # inserted by build_addendum14.py\n"
        if deviation and kind == 'code':
            body = patch_dev1(name, body)
        cell = nb.v4.new_markdown_cell(body) if kind == 'md' else nb.v4.new_code_cell(body)
        cell.id = f'bakd-a14c-{len(cells):02d}-{name}'
        if kind == 'code':
            ast.parse('\n'.join('' if l.lstrip().startswith('%') else l for l in body.splitlines()), cell.id)
        cells.append(cell)
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, STRESS_CELLS_SHA {sha[:16]}')
    return sha


def finish(cells, filename, mode, train_cells):
    train_src = '\n--cell--\n'.join(c.source for c in cells if c.cell_type == 'code' and c.id.split('-', 3)[-1] in train_cells)
    sha = hashlib.sha256(train_src.encode('utf-8')).hexdigest()
    setup = next(c for c in cells if c.id.endswith('-setup') and c.cell_type == 'code')
    setup.source += f"\nTRAIN_CODE_SHA = {sha!r}   # inserted by build_addendum14.py\n"
    notebook = nb.v4.new_notebook(cells=cells, metadata={
        'accelerator': 'GPU', 'colab': {'gpuType': 'T4', 'provenance': []},
        'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
    nb.validate(notebook)
    nb.write(notebook, here/filename)
    print(f'{filename}: {len(cells)} cells, MODE={mode}, TRAIN_CODE_SHA {sha[:16]}')
    return sha


if __name__ == '__main__':
    a1 = build_controls('addendum14_dryrun', 'MobileNetV4_addendum14_controls_dryrun.ipynb',
                        'DRY RUN of addendum 14, part A (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    a2 = build_controls('addendum14', 'MobileNetV4_addendum14_controls.ipynb',
                        'Addendum 14, part A — shuffled teacher, label smoothing and a cross-notebook repeat (exploratory)')
    assert a1 == a2
    s1 = build_session('addendum14_session_dryrun', 'MobileNetV4_addendum14_session_dryrun.ipynb',
                       'DRY RUN of addendum 14, part B (tiny data, 2 seeds, 2 epochs) — numbers are NOT results')
    s2 = build_session('addendum14_session', 'MobileNetV4_addendum14_session.ipynb',
                       'Addendum 14, part B — one more training session of E0 and KD (exploratory)')
    assert s1 == s2
    build_stress('addendum14_stress_dryrun', 'MobileNetV4_addendum14_stress_dryrun.ipynb',
                 'DRY RUN of addendum 14, part C (a few videos, seed 123) — numbers are NOT results')
    build_stress('addendum14_stress', 'MobileNetV4_addendum14_stress.ipynb',
                 'Addendum 14, part C — perturbation stress test of existing checkpoints (exploratory, scoring only)')
    build_stress('addendum14_stress', 'MobileNetV4_addendum14_stress_dev1.ipynb',
                 'Addendum 14, part C, deviation 1 — perturbation stress test (exploratory, scoring only)', deviation=True)
