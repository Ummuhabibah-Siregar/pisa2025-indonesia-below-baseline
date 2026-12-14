"""Unit tests for smcfcs_v2 (Stage 3, SAP v1.1 amendment 1). Appends to smc_test_log.json."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import json, time, sys
import numpy as np, pandas as pd
import statsmodels.api as sm
from scipy.special import expit
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv
import smcfcs_v2 as sv

LOG = []
def record(code, name, passed, detail):
    LOG.append(dict(code=code, test=name, passed=bool(passed), detail=detail))
    print(('LULUS ' if passed else 'GAGAL ') + code + ' ' + name + ' | ' + str(detail), flush=True)

def logit_int(y, x, z):
    return sm.GLM(y, sm.add_constant(np.column_stack([x, z, x * z])), family=sm.families.Binomial()).fit().params[3]

# true logit interaction in the population (same generator as diag_rq4)
r = np.random.default_rng(0); N = 400000
X = r.normal(size=N); Z = 0.3 * X + r.normal(size=N); S = 0.6 * X + 0.6 * Z + 0.25 * X * Z + r.normal(size=N)
TRUE = logit_int((S < 1.0).astype(float), X, Z)

def gen(rep):
    r = np.random.default_rng(300 + rep); n = 3000
    x = r.normal(size=n); z = 0.3 * x + r.normal(size=n)
    s = 0.6 * x + 0.6 * z + 0.25 * x * z + r.normal(size=n)
    bl2 = (s < 1.0).astype(float)
    mm = r.random(n) < expit(-1.6 - 0.9 * (s - s.mean()) / s.std())
    return x, z, s, bl2, mm

def run_core(x, z, s, bl2, mm, seed, focal):
    rng = np.random.default_rng(seed)
    cur = pd.DataFrame({'x': x, 'z': z.copy()})
    cur.loc[mm, 'z'] = rng.choice(z[~mm], mm.sum())
    def passive(f, local=False): f['xz'] = f.x * f.z
    passive(cur)
    sub = lambda f: np.column_stack([np.ones(len(f)), f.x, f.z, f.xz])
    cov = lambda f, v: np.column_stack([np.ones(len(f)), f.x])
    sv.smcfcs_core(cur, {'z': mm}, s if focal == 'linear' else bl2, sub, cov, passive, {'z': 'norm'}, rng,
                   cycles=10, focal=focal)
    return cur.z.to_numpy()

t0 = time.time()
res = {'full': [], 'linear': [], 'logit': []}
for rep in range(40):
    x, z, s, bl2, mm = gen(rep)
    res['full'].append(logit_int(bl2, x, z) - TRUE)
    for focal in ['linear', 'logit']:
        est = [logit_int(bl2, x, run_core(x, z, s, bl2, mm, 50000 + 10 * rep + m, focal)) for m in range(5)]
        res[focal].append(np.mean(est) - TRUE)
rb = {k: 100 * np.mean(v) / TRUE for k, v in res.items()}
mc = {k: 100 * np.std(v) / np.sqrt(len(v)) / abs(TRUE) for k, v in res.items()}
ok = all(abs(rb[k] - rb['full']) <= 2 * np.hypot(mc[k], mc['full']) + 2 for k in ['linear', 'logit'])
record('S1', 'SMC-FCS memulihkan interaksi logit setara data lengkap (40 replikasi x 5 imputasi)', ok,
       f"bias relatif: data lengkap {rb['full']:.1f}%, SMC linear {rb['linear']:.1f}%, SMC logit {rb['logit']:.1f}% "
       f"(MCSE ~{mc['linear']:.1f}%); {time.time() - t0:.0f} dtk")

# S2: categorical covariate (3 categories), outcome depends on it; MAR on outcome
def gen_cat(rep):
    r = np.random.default_rng(700 + rep); n = 3000
    x = r.normal(size=n)
    eta = np.c_[np.zeros(n), -0.5 + 0.6 * x, -1.5 + 0.9 * x]
    p = np.exp(eta) / np.exp(eta).sum(1, keepdims=True)
    c = (r.random(n)[:, None] > np.cumsum(p, 1)).sum(1).astype(float)
    y = 0.5 * x - 0.4 * (c == 1) - 0.9 * (c == 2) + r.normal(size=n)
    mm = r.random(n) < expit(-1.5 - 0.8 * (y - y.mean()) / y.std())
    return x, c, y, mm
b = {'full': [], 'smc': [], 'cc': []}
for rep in range(30):
    x, c, y, mm = gen_cat(rep)
    D = lambda cc: sm.add_constant(np.column_stack([x, cc == 1, cc == 2]).astype(float))
    b['full'].append(sm.OLS(y, D(c)).fit().params[3] + 0.9)
    b['cc'].append(sm.OLS(y[~mm], D(c)[~mm]).fit().params[3] + 0.9)
    est = []
    for m in range(5):
        rng = np.random.default_rng(80000 + 10 * rep + m)
        cur = pd.DataFrame({'x': x, 'c': c.copy()}); cur.loc[mm, 'c'] = rng.choice(c[~mm], mm.sum())
        def passive(f, local=False):
            f['c1'] = (f.c == 1).astype(float); f['c2'] = (f.c == 2).astype(float)
        passive(cur)
        sv.smcfcs_core(cur, {'c': mm}, y, lambda f: np.column_stack([np.ones(len(f)), f.x, f.c1, f.c2]),
                       lambda f, v: np.column_stack([np.ones(len(f)), f.x]), passive, {'c': 'cat'}, rng, cycles=10)
        est.append(sm.OLS(y, D(cur.c.to_numpy())).fit().params[3])
    b['smc'].append(np.mean(est) + 0.9)
rbc = {k: 100 * np.mean(v) / -0.9 for k, v in b.items()}
record('S2', 'SMC-FCS untuk kovariat kategorik (3 kategori) memulihkan koefisien (30 replikasi)',
       abs(rbc['smc']) < 5, f"bias relatif kategori 2: SMC {rbc['smc']:.1f}%, data lengkap {rbc['full']:.1f}%, kasus lengkap {rbc['cc']:.1f}%")

# Real data smoke run
D_ = DATA + '/'
stu, sch = iv.load(D_ + 'PISA_INDONESIA.sav', D_ + 'CY09_MS_SCH_PUF.sav')
d, sidx, strata_cols = iv.prepare(stu, sch)
pv1 = stu.PV1MATH.to_numpy(float)
rec = {}
t0 = time.time()
comp = sv.impute_rq4(d, sidx, strata_cols, pv1, seed=iv.seed_for(20261205, 0, 0), cycles=3, record=rec)
sec = time.time() - t0
fb = {k: sum(e['rejected_fallback'] for e in v) for k, v in rec.items()}
nan_free = comp[iv.TARGETS].notna().all().all()
cats = set(np.unique(comp.SKIPDAY)) <= {0, 1, 2} and set(np.unique(comp.SKIPCLS)) <= {0, 1, 2}
obs_same = all(np.allclose(comp.loc[~d[c].isna().to_numpy(), c], d.loc[~d[c].isna(), c]) for c in iv.TARGETS)
record('S3', 'Uji jalan data asli (PV1, 3 siklus): tanpa nilai kosong, kategori bolos sah, nilai teramati tidak berubah',
       nan_free and cats and obs_same, f'{sec:.0f} dtk untuk 3 siklus (~{sec / 3 * 20 / 60:.1f} menit untuk 20 siklus); '
       f'kasus yang jatuh ke cadangan (tidak lolos rejection): {fb}')
rng_out = {c: (round(float(np.mean((comp.loc[d[c].isna(), c] < d[c].min()) | (comp.loc[d[c].isna(), c] > d[c].max()))) * 100, 1))
           for c in sv.CONT}
record('S4', 'Nilai imputasi kontinu (model normal) di luar rentang teramati dicatat', True,
       f'% nilai imputasi di luar rentang teramati: {rng_out}')
c1 = sv.impute_rq4(d, sidx, strata_cols, pv1, seed=5, cycles=1)
c2 = sv.impute_rq4(d, sidx, strata_cols, pv1, seed=5, cycles=1)
record('S5', 'Reproduksibilitas SMC-FCS dengan seed sama', c1.equals(c2), 'identik')
json.dump(LOG, open(ROOT + '/v2/smc_test_log.json', 'w'), indent=1, default=str)
print('SELESAI', sum(l['passed'] for l in LOG), 'dari', len(LOG))
