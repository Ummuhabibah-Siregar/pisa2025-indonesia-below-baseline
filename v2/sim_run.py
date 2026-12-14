import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, os, pickle, time
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2')
import sim_v2 as S
OUT = ROOT + '/v2/sim_out'; os.makedirs(OUT, exist_ok=True)
REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 150
_cache = {}

def job(a):
    scn, rep = a
    if scn not in _cache:
        pop, cuts, m = S.population(scn); _cache[scn] = (pop, cuts, m, S.truth(pop, cuts))
    pop, cuts, m, tr = _cache[scn]
    t0 = time.time()
    out = S.one_rep(scn, rep, pop, cuts, m)
    res = S.summarise(out, tr)
    for x in res: x.update(scn=scn, rep=rep)
    pickle.dump(res, open(f'{OUT}/{scn}_{rep:03d}.pkl', 'wb'))
    return scn, rep, time.time() - t0

if __name__ == '__main__':
    jobs = [(s, r) for r in range(REPS) for s in ['S1', 'S2', 'S3', 'S4']]
    jobs = [a for a in jobs if not os.path.exists(f'{OUT}/{a[0]}_{a[1]:03d}.pkl')]
    print('jobs', len(jobs), flush=True)
    with Pool(2) as p:
        for i, (s, r, t) in enumerate(p.imap_unordered(job, jobs)):
            if i % 10 == 0: print(i, s, r, round(t), flush=True)
    print('DONE', flush=True)
