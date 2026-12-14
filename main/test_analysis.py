import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import time, numpy as np, sys
sys.path.insert(0, ROOT + '/main'); import analysis_v2 as A
D = A.Data()
obs = D.d
def wq(x, w, q):
    o = np.argsort(x); cw = np.cumsum(w[o]) / w[o].sum(); return x[o][np.searchsorted(cw, q)]
consts = dict(q={}, sd_escs=None)
for mod in ['BELONG', 'SELFREG', 'CURIO']:
    ok = obs[mod].notna().to_numpy(); consts['q'][mod] = [wq(obs[mod].to_numpy()[ok], D.w[ok], .1), wq(obs[mod].to_numpy()[ok], D.w[ok], .9)]
ok = obs.ESCS.notna().to_numpy(); consts['sd_escs'] = float(np.sqrt(np.cov(obs.ESCS.to_numpy()[ok], aweights=D.w[ok])))
print(consts)
comp = np.load('imp/pmm_pv01_m01.npz')['X']
t0 = time.time(); res = A.analyse_dataset(D, 'pmm', 0, comp, consts); print('pmm dataset', round(time.time() - t0, 1), 's', list(res))
X0 = D.design(comp, A.FULL); y = (D.pv[:, 0] >= 420.07).astype(float); X = np.column_stack([np.ones(len(y)), X0])
b = res['thr2'][0]; ex = np.array([A.fit_logit(X, y, D.wr[:, r], beta=b) for r in range(5)])
print('batched vs exact replicate max diff', np.abs(ex - res['thr2'][1][:5]).max())
import pickle; pickle.dump(consts, open('consts.pkl', 'wb'))
