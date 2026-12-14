"""Pool the weighted two-level model (sensitivity S-g, Additional file Table A15) with nested rules."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, pickle, numpy as np
_sys.path.insert(0, ROOT + '/v2'); import pool_v2 as pl
R = {}
for f in glob.glob(ROOT + '/sens/res/ml_pv*.pkl'):
    nm = f.split('/')[-1][:-4]; R[(int(nm.split('_pv')[1][:2]) - 1, int(nm.split('_m')[1]) - 1)] = pickle.load(open(f, 'rb'))
js = sorted({k[0] for k in R}); ms = sorted({k[1] for k in R})
Q = np.array([[R[(j, m)]['th'] for m in ms] for j in js]); U = np.array([[np.diag(R[(j, m)]['V']) for m in ms] for j in js])
p = pl.nested_pool(Q, U)
sig = np.exp(Q[:, :, -1]); p['icc'] = float(np.mean(sig ** 2 / (sig ** 2 + np.pi ** 2 / 3)))
pickle.dump(dict(ml_w=p), open(ROOT + '/t10/mlw.pkl', 'wb')); print('ICC', round(p['icc'], 3))
