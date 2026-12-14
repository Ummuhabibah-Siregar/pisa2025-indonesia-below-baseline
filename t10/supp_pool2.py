import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, glob, pickle, numpy as np
sys.path.insert(0, ROOT + '/main'); sys.path.insert(0, ROOT + '/v2')
import pool_v2 as pl, analysis_v2 as A
from scipy import stats
NOCUR = [t for t in A.FULL if t != 'CURIO']
Q, U = [], []
for j in range(10):
    qj, uj = [], []
    for m in range(5):
        b, B = pickle.load(open(f'res/nocur_pv{j+1:02d}_m{m+1:02d}.pkl', 'rb')); qj.append(b); uj.append(pl.brr_var(b, B))
    Q.append(qj); U.append(uj)
p = pl.nested_pool(np.array(Q), np.array(U))
out = {'nocur': {t: (np.exp(p['qbar'][3 + i]), np.exp(p['lo'][3 + i]), np.exp(p['hi'][3 + i]), p['p'][3 + i]) for i, t in enumerate(NOCUR)}}
for t in ['COGABIL', 'ENPROBS', 'SELFREG']: print(t, np.round(out['nocur'][t], 3))
# unweighted CC two-level: Rubin over 10 PVs (M = 1), model-based or sandwich variance
ths, Vs, th0s, b1s, V1s = [], [], [], [], []
for j in range(10):
    r = pickle.load(open(f'res/mlcc_pv{j+1:02d}.pkl', 'rb'))
    ths.append(r['th']); Vs.append(np.diag(r['V'])); th0s.append(r['th0']); b1s.append(r['b1']); V1s.append(np.diag(r['V1'])); n, G = r['n'], r['G']
def rub(q, u):
    q = np.array(q); u = np.array(u); qb = q.mean(0); B = q.var(0, ddof=1); T = u.mean(0) + 1.1 * B
    nu = 9 * (1 + u.mean(0) / (1.1 * B)) ** 2; se = np.sqrt(T); t = stats.t.ppf(.975, nu)
    return qb, qb - t * se, qb + t * se, 2 * stats.t.sf(abs(qb / se), nu)
two = rub(ths, Vs); one = rub(b1s, V1s)
s2 = np.exp(np.array(th0s)[:, 1]) ** 2; s2f = np.exp(np.array(ths)[:, -1]) ** 2
icc0 = np.mean(s2 / (s2 + np.pi ** 2 / 3)); icc1 = np.mean(s2f / (s2f + np.pi ** 2 / 3))
print('n', n, 'G', G, 'ICC null', round(icc0, 3), 'ICC full', round(icc1, 3))
out['mlcc'] = dict(two=two, one=one, n=n, G=G, icc0=icc0, icc1=icc1)
for i, t in enumerate(A.FULL):
    print(f"{t:16s} one {np.exp(one[0][i+1]):.2f} [{np.exp(one[1][i+1]):.2f}; {np.exp(one[2][i+1]):.2f}]  two {np.exp(two[0][i+1]):.2f} [{np.exp(two[1][i+1]):.2f}; {np.exp(two[2][i+1]):.2f}] p {two[3][i+1]:.3f}")
pickle.dump(out, open('supp_slow.pkl', 'wb'))
