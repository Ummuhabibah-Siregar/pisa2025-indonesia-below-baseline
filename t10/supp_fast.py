"""Stage 10 supplementary quantities from the v2.0.0 datasets (no new model fits except linear VIF regressions)."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, glob, pickle, numpy as np, pandas as pd
from scipy.special import expit
sys.path.insert(0, ROOT + '/sens'); sys.path.insert(0, ROOT + '/main'); sys.path.insert(0, ROOT + '/v2')
import analysis_v2 as A, impute_v2 as iv, pool_v2 as pl, pool_main as PM
import os
class SP:
    @staticmethod
    def load(prefix, base=ROOT + '/sens/res'):
        R = {}
        for f in glob.glob(f'{base}/{prefix}_pv*.pkl'):
            nm = f.split('/')[-1][:-4]; j = int(nm.split('_pv')[1][:2]) - 1; m = int(nm.split('_m')[1]) - 1
            R[(j, m)] = pickle.load(open(f, 'rb'))
        js = sorted({k[0] for k in R}); ms = sorted({k[1] for k in R})
        return R, [j for j in js if all((j, m) in R for m in ms)], ms
from sens_analysis import D
w = D.w; out = {}
obs = D.d
def wsd(x):
    ok = ~np.isnan(x); m = np.average(x[ok], weights=w[ok]); return float(np.sqrt(np.average((x[ok] - m) ** 2, weights=w[ok])))
def wq(x, q):
    ok = ~np.isnan(x); o = np.argsort(x[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]; return float(x[ok][o][np.searchsorted(cw, q)])
escs_obs = obs.ESCS.to_numpy(float)
sch = pd.Series(escs_obs).groupby(D.sidx).transform('mean').to_numpy()
SD = {t: wsd(obs[t].to_numpy(float)) for t in ['CURIO', 'SELFREG', 'COGABIL', 'ENPROBS', 'BELONG', 'FEELSAFE', 'FAMSUP', 'ESCS', 'EDUSHORT', 'STAFFSHORT', 'NEGSCLIM', 'CERT_TEACH']}
SD['SCH_ESCS'] = wsd(sch)
out['SD'] = SD
CONT = list(SD)
DICH = {'MALE': ('MALE', []), 'SKIP_DAY_1-2x': ('SKIP_DAY_1-2x', ['SKIP_DAY_3x+']), 'SKIP_DAY_3x+': ('SKIP_DAY_3x+', ['SKIP_DAY_1-2x']),
        'SKIP_CLASS_1-2x': ('SKIP_CLASS_1-2x', ['SKIP_CLASS_3x+']), 'SKIP_CLASS_3x+': ('SKIP_CLASS_3x+', ['SKIP_CLASS_1-2x']),
        'PRIVATE': ('PRIVATE', []), 'LOC_TOWN': ('LOC_TOWN', ['LOC_CITY']), 'LOC_CITY': ('LOC_CITY', ['LOC_TOWN'])}
F = A.FULL; ix = {t: i + 1 for i, t in enumerate(F)}

R, js, ms = PM.load('pmm')
def ame_all(X, betas):
    """betas: (K, P+1) -> (K, len(F)) AME on P(below Level 2) = -AME on P(>= Level 2)."""
    res = []
    for t in F:
        if t in SD:
            a = X.copy(); b = X.copy(); a[:, ix[t]] -= SD[t] / 2; b[:, ix[t]] += SD[t] / 2
        else:
            k, others = DICH[t]; a = X.copy(); b = X.copy(); a[:, ix[k]] = 0; b[:, ix[k]] = 1
            for o in others: a[:, ix[o]] = 0; b[:, ix[o]] = 0
        res.append(-(expit(b @ betas.T) - expit(a @ betas.T)).T @ w / w.sum())
    return np.array(res).T * 100
Q, U = [], []
cor_acc = []; 
for j in js:
    qj, uj = [], []
    for m in ms:
        comp = np.load(f'{ROOT}/main/imp/pmm_pv{j+1:02d}_m{m+1:02d}.npz')['X']
        X = np.column_stack([np.ones(len(w)), D.design(comp, F)])
        b, B = R[(j, m)]['thr2']
        e = ame_all(X, np.vstack([b, B])); qj.append(e[0]); uj.append(pl.brr_var(e[0], e[1:]))
        if m < 2:
            C = [t for t in ['CURIO', 'SELFREG', 'COGABIL', 'ENPROBS', 'BELONG', 'FEELSAFE', 'FAMSUP', 'ESCS', 'SCH_ESCS', 'EDUSHORT', 'STAFFSHORT', 'NEGSCLIM', 'CERT_TEACH']]
            Z = X[:, [ix[t] for t in C]]; Zc = Z - np.average(Z, axis=0, weights=w)
            cv = (Zc * w[:, None]).T @ Zc / w.sum(); sd = np.sqrt(np.diag(cv)); cor_acc.append(cv / np.outer(sd, sd))
    Q.append(qj); U.append(uj)
pr = pl.nested_pool(np.array(Q), np.array(U))
out['AME'] = pd.DataFrame(dict(term=F, AME=pr['qbar'], lo=pr['lo'], hi=pr['hi'], p=pr['p']))
out['COR'] = (C, np.mean(cor_acc, axis=0))
# VIF on first dataset (PV1, m1)
comp = np.load(ROOT + '/main/imp/pmm_pv01_m01.npz')['X']; Z = D.design(comp, F)
vif = []
for k in range(Z.shape[1]):
    y = Z[:, k]; Xo = np.column_stack([np.ones(len(y)), np.delete(Z, k, 1)])
    bb = np.linalg.lstsq(Xo * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0]
    r = y - Xo @ bb; ym = np.average(y, weights=w); r2 = 1 - np.average(r ** 2, weights=w) / np.average((y - ym) ** 2, weights=w)
    vif.append(1 / (1 - r2))
out['VIF'] = dict(zip(F, vif))
# OR per Indonesian SD: ordinal and thresholds
def pooled(f):
    Qa, Ua, _ = PM.arr(R, js, ms, f); return pl.nested_pool(Qa, Ua)
ordp = pooled(lambda r: r['ord']); out['ord'] = ordp
thr = {k: pooled(lambda r, k=k: (r[f'thr{k}'][0][1:], r[f'thr{k}'][1][:, 1:])) for k in range(3)}
out['thr'] = thr
# numeric example: ESCS thr0, thr2, difference
ie = F.index('ESCS')
d02 = pooled(lambda r: (r['thr0'][0][1:] - r['thr2'][0][1:], r['thr0'][1][:, 1:] - r['thr2'][1][:, 1:]))
out['example'] = {lab: {k: float(v[ie]) for k, v in p.items() if np.ndim(v)} for lab, p in (('1b', thr[0]), ('L2', thr[2]), ('diff', d02))}
# Figure 4 probabilities from SMC-FCS RQ4 model
Rs, jss, mss = PM.load('smcrq4'); T = A.INTER; it = {t: i + 1 for i, t in enumerate(T)}
qE = [wq(escs_obs, q) for q in (0.1, 0.5, 0.9)]
Qf, Uf = [], []
for j in jss:
    qj, uj = [], []
    for m in mss:
        comp = np.load(f'{ROOT}/main/imp/smcrq4_pv{j+1:02d}_m{m+1:02d}.npz')['X']
        Xi = D.design(comp, T); mu = np.average(Xi, axis=0, weights=w)
        for t in ['SKIP_DAY_1-2x', 'SKIP_DAY_3x+', 'SKIP_CLASS_1-2x', 'SKIP_CLASS_3x+']: mu[T.index(t)] = 0
        rows = []
        for foc in ('BELONG', 'SELFREG'):
            for e in qE:
                for s in (-1, 0, 1):
                    x = mu.copy(); x[T.index('ESCS')] = e; x[T.index(foc)] = mu[T.index(foc)] + s * SD[foc]
                    x[T.index('BELONGxESCS')] = x[T.index('BELONG')] * e; x[T.index('SELFREGxESCS')] = x[T.index('SELFREG')] * e
                    rows.append(np.concatenate([[1], x]))
        Xp = np.array(rows); b, B = Rs[(j, m)]['rq4']
        pb = expit(Xp @ b) * 100; pB = expit(Xp @ B.T).T * 100
        qj.append(pb); uj.append(pl.brr_var(pb, pB))
    Qf.append(qj); Uf.append(uj)
out['fig4'] = pl.nested_pool(np.array(Qf), np.array(Uf)); out['fig4_q'] = qE
# gologit and cert bands (sensitivity datasets)
Rg, jg, mg = SP.load('gologit')
out['gologit'] = {k: pl.nested_pool(*PM.arr(Rg, jg, mg, lambda r, k=k: (r['b'][k, 1:], r['B'][:, k, 1:]))[:2]) for k in range(3)}
out['gologit_cross'] = max(Rg[x]['cross_sep'] for x in Rg)
Rc, jc, mc = SP.load('cert')
out['cert'] = {k: pl.nested_pool(*PM.arr(Rc, jc, mc, lambda r, k=k: (r[f'cat_thr{k}'][0][-4:], r[f'cat_thr{k}'][1][:, -4:]))[:2]) for k in range(3)}
pickle.dump(out, open(ROOT + '/t10/supp_fast.pkl', 'wb'))
print(out['AME'].round(3)); print(out['SD']); print(out['VIF']); print(out['example'])
f = out['fig4']; print(np.round(f['qbar'], 1).reshape(2, 3, 3)); print(qE)
for k in range(3): print('cert', k, np.round(np.exp(out['cert'][k]['qbar']), 2))
print('cross', out['gologit_cross'])
