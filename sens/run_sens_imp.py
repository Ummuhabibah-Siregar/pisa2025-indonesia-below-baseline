import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, os, time, numpy as np
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2'); import impute_v2 as iv, smcfcs_v2 as sv
D = DATA + '/'; OUT = ROOT + '/sens/imp'; os.makedirs(OUT, exist_ok=True)
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav'); d, sidx, strata = iv.prepare(stu, sch)
PV = {j: stu[iv.PV[j]].to_numpy(float) for j in range(10)}; COLS = iv.TARGETS + iv.SCHOOL
DELTAS = {f'd{v}{int(abs(dl) * 100)}': ({v: dl} if v != 'ALL' else {k: dl for k in ['ESCS', 'BELONG', 'SELFREG', 'CURIO']})
          for v in ['ESCS', 'BELONG', 'SELFREG', 'CURIO', 'ALL'] for dl in (-0.10, -0.25)}
BASES = {'fe': 30001, 'norm': 30002, 'smclogit': 30003}
BASES.update({k: 30010 + i for i, k in enumerate(DELTAS)})
def job(a):
    route, j, m = a; f = f'{OUT}/{route}_pv{j + 1:02d}_m{m + 1:02d}.npz'
    if os.path.exists(f): return a, 0
    t0 = time.time(); seed = iv.seed_for(BASES[route] * 1000, j, m)
    if route == 'fe': comp, _, _ = iv.impute_one(d, sidx, strata, PV[j], seed, cycles=50, trace=False, fe=True)
    elif route == 'norm': comp, _, _ = iv.impute_one(d, sidx, strata, PV[j], seed, cycles=50, trace=False, method='norm')
    elif route == 'smclogit': comp = sv.impute_rq4(d, sidx, strata, PV[j], seed, cycles=40, focal='logit')
    else: comp, _, _ = iv.impute_one(d, sidx, strata, PV[j], seed, cycles=50, trace=False, delta=DELTAS[route])
    np.savez_compressed(f, X=comp[COLS].to_numpy(np.float64)); return a, time.time() - t0
if __name__ == '__main__':
    routes = ['norm'] + list(DELTAS) + ['fe', 'smclogit']
    jobs = [(r, j, m) for r in routes for j in range(10) for m in range(5)]
    print('jobs', len(jobs), flush=True)
    with Pool(2) as p:
        for i, (a, t) in enumerate(p.imap(job, jobs)): print(i, a, round(t), flush=True)
    print('DONE', flush=True)
