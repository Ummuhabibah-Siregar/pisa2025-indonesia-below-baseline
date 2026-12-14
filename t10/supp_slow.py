"""Stage 10 supplementary: ordinal model without CURIO (PMM, 5 imputations per PV) and unweighted two-level model on complete cases."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, os, pickle, time, numpy as np
sys.path.insert(0, ROOT + '/sens'); sys.path.insert(0, ROOT + '/main'); sys.path.insert(0, ROOT + '/v2')
import sens_analysis as S, analysis_v2 as A, impute_v2 as iv
from multiprocessing import Pool
D = S.D; OUT = ROOT + '/t10/res'
NOCUR = [t for t in A.FULL if t != 'CURIO']

def job(jm):
    j, m = jm; nm = f'{OUT}/nocur_pv{j+1:02d}_m{m+1:02d}.pkl'
    if os.path.exists(nm): return
    comp = np.load(f'{ROOT}/main/imp/pmm_pv{j+1:02d}_m{m+1:02d}.npz')['X']
    X0 = D.design(comp, NOCUR); y4 = np.digitize(D.pv[:, j], iv.CUTS3)
    b = A.fit_ologit(X0, y4, D.w)
    B = np.array([A.fit_ologit(X0, y4, D.wr[:, r], par=b) for r in range(80)])
    pickle.dump((b, B), open(nm, 'wb')); print(nm, flush=True)

def ml_cc(j):
    nm = f'{OUT}/mlcc_pv{j+1:02d}.pkl'
    if os.path.exists(nm): return
    obs = D.d; comp = np.column_stack([obs[c].to_numpy(float) for c in A.COLS])
    X0 = D.design(comp, A.FULL)
    ok = ~np.isnan(np.column_stack([comp[:, :len(iv.TARGETS) + len(iv.SCHOOL)], X0])).any(1)
    g = np.unique(D.sidx[ok], return_inverse=True)[1]
    y = (D.pv[ok, j] < iv.CUTS3[2]).astype(float); X = np.column_stack([np.ones(ok.sum()), X0[ok]])
    one = np.ones(ok.sum()); w2 = np.ones(g.max() + 1)
    th, V = S.fit_ri_logit_w(X, y, g, one, w2)
    th0, V0 = S.fit_ri_logit_w(X[:, :1], y, g, one, w2)
    b1 = A.fit_logit(X, y, one); p = 1 / (1 + np.exp(-X @ b1)); V1 = np.linalg.inv((X * (p * (1 - p))[:, None]).T @ X)
    pickle.dump(dict(th=th, V=V, th0=th0, V0=V0, b1=b1, V1=V1, n=int(ok.sum()), G=int(g.max() + 1)), open(nm, 'wb')); print(nm, flush=True)

if __name__ == '__main__':
    t = time.time(); job((0, 0)); print('one ologit set', time.time() - t, flush=True)
    with Pool(2) as p:
        p.map(ml_cc, range(10))
        p.map(job, [(j, m) for j in range(10) for m in range(5)])
    print('DONE', flush=True)
