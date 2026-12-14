import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, time, pickle, os
from multiprocessing import Pool
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv, smcfcs_v2 as sv
D=DATA + '/'; OUT=ROOT + '/t4/pilot40'; os.makedirs(OUT, exist_ok=True)
stu, sch = iv.load(D+'PISA_INDONESIA.sav', D+'CY09_MS_SCH_PUF.sav'); d, sidx, strata = iv.prepare(stu, sch)
pv = stu.PV1MATH.to_numpy(float)
def job(m):
    t0=time.time(); rec={}
    comp = sv.impute_rq4(d, sidx, strata, pv, seed=iv.seed_for(20261206, 0, m), cycles=40, record=rec)
    pickle.dump(dict(trace=rec['_trace'], sec=time.time()-t0), open(f'{OUT}/smc40_pv1_m{m+1:02d}.pkl','wb'))
    return m, time.time()-t0
if __name__=='__main__':
    with Pool(2) as p:
        for m,s in p.imap_unordered(job, range(20)): print(m+1, round(s), flush=True)
    print('DONE', flush=True)
