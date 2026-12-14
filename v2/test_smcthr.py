import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, time, json, numpy as np
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv, smcfcs_v2 as sv
D = DATA + '/'
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav'); d, sidx, strata = iv.prepare(stu, sch)
pv = stu.PV1MATH.to_numpy(float); LOG = []
def rec(code, name, ok, det):
    LOG.append(dict(code=code, test=name, passed=bool(ok), detail=det)); print(('LULUS ' if ok else 'GAGAL ') + code, name, '|', det, flush=True)
r = {}; t0 = time.time()
c = sv.impute_thr(d, sidx, strata, pv, seed=iv.seed_for(20261207, 0, 0), cycles=3, record=r); sec = time.time() - t0
fb = {k: sum(e['rejected_fallback'] for e in v) for k, v in r.items() if k != '_trace'}
ok = c[iv.TARGETS].notna().all().all() and set(np.unique(c.SKIPDAY)) <= {0, 1, 2} and set(np.unique(c.SKIPCLS)) <= {0, 1, 2} \
     and all(np.allclose(c.loc[d[v].notna().to_numpy(), v], d.loc[d[v].notna(), v]) for v in iv.TARGETS)
rec('S6', 'SMC-FCS multinomial, data asli (PV1, 3 siklus): tanpa nilai kosong, kategori sah, nilai teramati tetap', ok,
    f'{sec:.0f} dtk untuk 3 siklus (~{sec / 3 * 40 / 60:.1f} menit untuk 40 siklus); cadangan rejection: {fb}')
c1 = sv.impute_thr(d, sidx, strata, pv, seed=9, cycles=1); c2 = sv.impute_thr(d, sidx, strata, pv, seed=9, cycles=1)
rec('S7', 'Reproduksibilitas SMC-FCS multinomial', c1.equals(c2), 'identik')
json.dump(LOG, open(ROOT + '/v2/smcthr_test_log.json', 'w'), indent=1, default=str)
