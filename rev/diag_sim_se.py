"""Diagnose SE calibration in the Stage 9 simulation: BRR alone (true scores) vs PV component."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, numpy as np, pickle
sys.path.insert(0, ROOT + '/v2')
import sim_v2 as S, pool_v2 as pl
scn = sys.argv[1]; R = int(sys.argv[2])
pop, cuts, m = S.population(scn); tr = S.truth(pop, cuts); S.cuts_g = cuts
idx = {'escs_1b': 0, 'escs_L2': 2, 'contr': 3}
rec = []
for rep in range(R):
    d, Wr, sidx, r = S.sample(pop, m, scn, rep); W = d.W.to_numpy()
    PVs = S.plausible_values(d, sidx, r)
    q0, u0, _ = S.analyse(d, d.S.to_numpy(), W, Wr)            # true latent score, no measurement error
    Q, U = [], []
    for j in range(S.N_PV):
        q, u, _ = S.analyse(d, PVs[:, j], W, Wr); Q.append([q]); U.append([u])
    Q = np.array(Q); U = np.array(U)
    pr = pl.nested_pool(Q, U)
    Ub = U.mean((0, 1)); B = Q[:, 0].var(0, ddof=1)
    rec.append(dict(q0=q0, u0=u0, qbar=pr['qbar'], Ub=Ub, B=B, T=pr['se'] ** 2))
pickle.dump(dict(rec=rec, tr=tr), open(f'diag_{scn}.pkl', 'wb'))
q0 = np.array([x['q0'] for x in rec]); u0 = np.array([x['u0'] for x in rec]); qb = np.array([x['qbar'] for x in rec])
Ub = np.array([x['Ub'] for x in rec]); B = np.array([x['B'] for x in rec]); T = np.array([x['T'] for x in rec])
names = ['escs_1b', 'escs_1a', 'escs_L2'] + [f'contr_{p}' for p in S.PRED]
for k in (0, 2, 3):
    print(f"{scn} {names[k]:12s} TRUE-SCORE: emp_sd {q0[:,k].std(ddof=1):.4f} brr_se {np.sqrt(u0[:,k].mean()):.4f} ratio {np.sqrt(u0[:,k].mean())/q0[:,k].std(ddof=1):.2f} bias {q0[:,k].mean()-np.r_[tr['escs'], tr['contrast_all']][k]:+.3f} | PV: emp_sd {qb[:,k].std(ddof=1):.4f} sqrtUb {np.sqrt(Ub[:,k].mean()):.4f} sqrt(1.2B) {np.sqrt(1.2*B[:,k].mean()):.4f} se {np.sqrt(T[:,k].mean()):.4f} ratio {np.sqrt(T[:,k].mean())/qb[:,k].std(ddof=1):.2f} bias {qb[:,k].mean()-np.r_[tr['escs'], tr['contrast_all']][k]:+.3f}")
