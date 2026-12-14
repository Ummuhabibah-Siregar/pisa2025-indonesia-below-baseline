"""Stage 4 pilot: 20 imputations for PV1 and PV2 with both imputation routes (no analysis models)."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, time, pickle, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv
import smcfcs_v2 as sv

D = DATA + '/'
OUT = ROOT + '/t4/pilot'
os.makedirs(OUT, exist_ok=True)
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav')
d, sidx, strata = iv.prepare(stu, sch)
PVS = {j: stu[iv.PV[j]].to_numpy(float) for j in (0, 1)}
M = 20
BASE_PMM, BASE_SMC = 20261204, 20261205


def job(args):
    route, j, m = args
    t0 = time.time()
    if route == 'pmm':
        comp, tr, ds = iv.impute_one(d, sidx, strata, PVS[j], seed=iv.seed_for(BASE_PMM, j, m), cycles=50)
        res = dict(comp=comp, trace=tr, donor=ds)
    else:
        rec = {}
        comp = sv.impute_rq4(d, sidx, strata, PVS[j], seed=iv.seed_for(BASE_SMC, j, m), cycles=20, record=rec)
        res = dict(comp=comp, trace=rec['_trace'],
                   fallback={k: sum(e['rejected_fallback'] for e in v) for k, v in rec.items() if k != '_trace'})
    res['sec'] = time.time() - t0
    pickle.dump(res, open(f'{OUT}/{route}_pv{j + 1}_m{m + 1:02d}.pkl', 'wb'))
    return route, j, m, res['sec']


if __name__ == '__main__':
    jobs = [(r, j, m) for r in ('pmm', 'smc') for j in (0, 1) for m in range(M)]
    jobs = [a for a in jobs if not os.path.exists(f'{OUT}/{a[0]}_pv{a[1] + 1}_m{a[2] + 1:02d}.pkl')]
    print('jobs', len(jobs), flush=True)
    with Pool(2) as p:
        for r, j, m, sec in p.imap_unordered(job, jobs):
            print(f'{r} PV{j + 1} m{m + 1}: {sec:.0f}s', flush=True)
    print('DONE', flush=True)
