"""Stage 7: all imputations for the main analysis (SAP v1.3). Saves compact completed datasets."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, os, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv, smcfcs_v2 as sv
D = DATA + '/'; OUT = ROOT + '/main/imp'; os.makedirs(OUT, exist_ok=True)
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav'); d, sidx, strata = iv.prepare(stu, sch)
PV = {j: stu[iv.PV[j]].to_numpy(float) for j in range(10)}
COLS = iv.TARGETS + iv.SCHOOL
def job(a):
    route, j, m = a
    f = f'{OUT}/{route}_pv{j + 1:02d}_m{m + 1:02d}.npz'
    if os.path.exists(f): return a, 0
    t0 = time.time()
    if route == 'pmm':
        comp, tr, ds = iv.impute_one(d, sidx, strata, PV[j], seed=iv.seed_for(20261204, j, m), cycles=50, trace=False)
    elif route == 'smcthr':
        comp = sv.impute_thr(d, sidx, strata, PV[j], seed=iv.seed_for(20261207, j, m), cycles=40)
    else:
        comp = sv.impute_rq4(d, sidx, strata, PV[j], seed=iv.seed_for(20261205, j, m), cycles=40)
    np.savez_compressed(f, X=comp[COLS].to_numpy(np.float64))
    return a, time.time() - t0
if __name__ == '__main__':
    jobs = [('pmm', j, m) for j in range(10) for m in range(20)] + [('smcthr', j, m) for j in range(10) for m in range(5)] \
         + [('smcrq4', j, m) for j in range(10) for m in range(20)]
    print('jobs', len(jobs), flush=True)
    with Pool(2) as p:
        for i, (a, t) in enumerate(p.imap(job, jobs)):
            print(i, a, round(t), flush=True)
    print('DONE', flush=True)
