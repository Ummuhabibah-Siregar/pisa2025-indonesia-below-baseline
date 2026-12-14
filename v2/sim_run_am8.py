import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, os, pickle, time
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2')
import sim_v2 as S
OUT = ROOT + '/v2/sim_out_am8'; os.makedirs(OUT, exist_ok=True)
_c = {}
def job(a):
    scn, rep = a
    if scn not in _c:
        pop, cuts, m = S.population(scn); _c[scn] = (pop, cuts, m, S.truth(pop, cuts))
    pop, cuts, m, tr = _c[scn]; t0 = time.time()
    res = S.summarise(S.one_rep_am8(scn, rep, pop, cuts, m), tr)
    for x in res: x.update(scn=scn, rep=rep)
    pickle.dump(res, open(f'{OUT}/{scn}_{rep:03d}.pkl', 'wb'))
    return scn, rep, time.time() - t0
if __name__ == '__main__':
    jobs = [(s, r) for r in range(150) for s in ['S1', 'S2', 'S3', 'S4']]
    jobs = [a for a in jobs if not os.path.exists(f'{OUT}/{a[0]}_{a[1]:03d}.pkl')]
    print('jobs', len(jobs), flush=True)
    with Pool(2) as p:
        for i, (s, r, t) in enumerate(p.imap_unordered(job, jobs)):
            if i % 20 == 0: print(i, s, r, round(t), flush=True)
    print('DONE', flush=True)
