"""Stage 5 (pooling) and Stage 6 (BRR) validation. Writes pool_brr_log.json.
Stage 6 uses only a gender-only model, so no substantive result is inspected."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import json, sys, time
import numpy as np, pandas as pd
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy import stats
from scipy.special import expit
sys.path.insert(0, ROOT + '/v2')
import pool_v2 as pl
import impute_v2 as iv

LOG = []
def record(code, name, passed, detail):
    LOG.append(dict(code=code, test=name, passed=bool(passed), detail=detail))
    print(('LULUS ' if passed else 'GAGAL ') + code + ' ' + name + ' | ' + str(detail), flush=True)

# ---------------- Stage 5: pooling
rng = np.random.default_rng(42)
N, M, P = 10, 20, 4
q = rng.normal(size=(N, 1, P)) * 0.05 + rng.normal(size=(N, M, P)) * 0.02 + np.array([0.3, -0.1, 0.0, 1.2])
U = rng.uniform(0.001, 0.003, size=(N, M, P))
res = pl.nested_pool(q, U)
# manual computation with explicit loops (independent of the vectorised code)
man = {}
for p in range(P):
    s = 0.0
    for j in range(N):
        for m in range(M): s += q[j, m, p]
    qbar = s / (N * M)
    ub = sum(U[j, m, p] for j in range(N) for m in range(M)) / (N * M)
    qj = [sum(q[j, m, p] for m in range(M)) / M for j in range(N)]
    B = sum((x - qbar) ** 2 for x in qj) / (N - 1)
    W = sum((q[j, m, p] - qj[j]) ** 2 for j in range(N) for m in range(M)) / (N * (M - 1))
    T = ub + (1 + 1 / N) * B + (1 - 1 / M) * W
    nu = 1 / ((((1 + 1 / N) * B / T) ** 2) / (N - 1) + (((1 - 1 / M) * W / T) ** 2) / (N * (M - 1)))
    man.setdefault('qbar', []).append(qbar); man.setdefault('B', []).append(B); man.setdefault('W', []).append(W)
    man.setdefault('T', []).append(T); man.setdefault('nu', []).append(nu)
diff = max(np.max(np.abs(np.array(man[k]) - res[k])) for k in ['qbar', 'B', 'W', 'T'])
dnu = np.max(np.abs(np.array(man['nu']) - res['nu']) / np.array(man['nu']))
record('P1', 'Rumus nested (q, B, W, T, nu) sama dengan hitungan manual', diff < 1e-6 and dnu < 1e-6,
       f'selisih maksimum q/B/W/T = {diff:.1e}; selisih relatif nu = {dnu:.1e}')

# P2: special case without imputation variance reproduces OECD PV rule (Indonesia mathematics mean)
D = DATA + '/'
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav')
w = stu.W_FSTUWT.to_numpy(float); wr = stu[iv.REP].to_numpy(float)
qq, uu = [], []
for p in iv.PV:
    y = stu[p].to_numpy(float); m_ = np.average(y, weights=w); mr = (wr.T @ y) / wr.sum(0)
    qq.append([m_]); uu.append(pl.brr_var(np.array([m_]), mr[:, None]))
qq = np.array(qq)[:, None, :].repeat(2, axis=1); uu = np.array(uu)[:, None, :].repeat(2, axis=1)
r2 = pl.nested_pool(qq, uu)
record('P2', 'Tanpa varians imputasi, rumus nested = aturan PV OECD (rata-rata matematika Indonesia)',
       abs(r2['se'][0] - 2.1008) < 5e-5 and abs(r2['W'][0]) < 1e-12,
       f"SE = {r2['se'][0]:.4f} (OECD 2,1008); varians sampling {r2['Ubar'][0]:.4f} (OECD 4,2969)")

# P3: Wald with one parameter equals squared t when nu is large
Uc = np.zeros((N, M, P, P))
for j in range(N):
    for m in range(M): Uc[j, m] = np.diag(U[j, m])
wd = pl.nested_wald(q, Uc, idx=[3])
z2 = (res['qbar'][3] / res['se'][3]) ** 2
ok3 = (abs(wd['stat'] - z2) < 1e-9) if wd['ref'] == 'chi2' else (abs(wd['stat'] - z2) < 1e-9)
record('P3', 'Uji Wald satu parameter = kuadrat statistik t', ok3, f"Wald {wd['stat']:.6f}; t^2 {z2:.6f}; acuan {wd['ref']}, nu min {wd['nu_min']:.0f}")

# P4: Holm equals statsmodels
pv_ = rng.uniform(0, 0.2, 21)
record('P4', 'Koreksi Holm sama dengan statsmodels', np.allclose(pl.holm(pv_), multipletests(pv_, method='holm')[1]), '21 nilai p acak')

# P5: flat Rubin equals manual
fr = pl.flat_rubin(q, U)
qf = q.reshape(-1, P); L = qf.shape[0]
Tm = U.reshape(-1, P).mean(0) + (1 + 1 / L) * qf.var(0, ddof=1)
record('P5', 'Rubin datar (S-h) sama dengan hitungan manual', np.allclose(fr['T'], Tm), f'{L} dataset')

# P6: contrast variance from paired replicates = var1 + var2 - 2 cov
qr = rng.normal(size=(80, 2)) @ np.array([[1, 0.6], [0, 0.8]]) * 0.05 + np.array([0.2, 0.5])
q0 = np.array([0.21, 0.49])
vd = pl.brr_var(q0[0] - q0[1], (qr[:, 0] - qr[:, 1])[:, None])[0]
C = pl.brr_cov(q0, qr)
naive = C[0, 0] + C[1, 1]
record('P6', 'Varians kontras dari replikasi berpasangan = var1 + var2 - 2 kov', abs(vd - (C[0, 0] + C[1, 1] - 2 * C[0, 1])) < 1e-12,
       f'varians kontras {vd:.5f}; jika kovarians diabaikan {naive:.5f} (berlebih {100 * (naive / vd - 1):.0f}%)')

# ---------------- Stage 6: BRR on regression coefficients (gender-only model)
def fit_logit(X, y, wt, beta=None, tol=1e-10):
    wt = wt / wt.mean(); b = np.zeros(X.shape[1]) if beta is None else beta.copy()
    for _ in range(100):
        p = expit(X @ b); g = X.T @ (wt * (y - p)); H = X.T @ (X * (wt * p * (1 - p))[:, None])
        st = np.linalg.solve(H, g); b += st
        if np.max(np.abs(st)) < tol: return b
    raise RuntimeError
male = (stu.ST004D01T == 2).to_numpy(float)
X = np.column_stack([np.ones(len(male)), male])
y = (stu.PV1MATH.to_numpy(float) < iv.CUTS3[2]).astype(float)
b = fit_logit(X, y, w)
bs = sm.GLM(y, X, family=sm.families.Binomial(), var_weights=w / w.mean()).fit().params
record('B1', 'Logit Newton tertimbang = statsmodels GLM', np.max(np.abs(b - bs)) < 1e-7, f'selisih maksimum {np.max(np.abs(b - bs)):.1e}')
t0 = time.time()
br_own = np.array([fit_logit(X, y, wr[:, r], beta=b) for r in range(80)])
br_sm = np.array([sm.GLM(y, X, family=sm.families.Binomial(), var_weights=wr[:, r] / wr[:, r].mean()).fit().params for r in range(80)])
se_own = np.sqrt(pl.brr_var(b, br_own)); se_sm = np.sqrt(pl.brr_var(bs, br_sm))
record('B2', 'SE BRR-Fay koefisien: kode sendiri = statsmodels per replikasi', np.max(np.abs(se_own - se_sm)) < 1e-6,
       f'SE {se_own.round(6)} vs {se_sm.round(6)}; {time.time() - t0:.0f} dtk')
# B3: replicate weights normalisation does not change estimates (scale invariance)
b_s = fit_logit(X, y, w * 3.7)
record('B3', 'Estimasi tidak berubah bila bobot dikalikan konstanta', np.max(np.abs(b_s - b)) < 1e-9, 'bobot x 3,7')
# B4: warm start for replicates converges to the same solution as a cold start
br_cold = np.array([fit_logit(X, y, wr[:, r]) for r in range(5)])
record('B4', 'Start dari estimasi penuh (warm start) untuk replikasi = start dari nol', np.max(np.abs(br_cold - br_own[:5])) < 1e-8, '5 replikasi')
json.dump(LOG, open(ROOT + '/v2/pool_brr_log.json', 'w'), indent=1, default=str)
print('SELESAI', sum(l['passed'] for l in LOG), 'dari', len(LOG))
