"""Write every supplementary quantity reported in the article to outputs/Tambahan_v2.0.0_PISA2025.xlsx (numeric, unrounded).
Inputs: t10/supp_fast.pkl, t10/supp_slow.pkl, t10/mlw.pkl, sens/res (cc), rev/diag_S*.pkl, main and simulation workbooks."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
import glob, pickle, numpy as np, pandas as pd
for d in ('v2', 'main'): _sys.path.insert(0, ROOT + '/' + d)
import pool_v2 as pl, analysis_v2 as A
from scipy import stats
F = A.FULL
sf = pickle.load(open(ROOT + '/t10/supp_fast.pkl', 'rb')); ss = pickle.load(open(ROOT + '/t10/supp_slow.pkl', 'rb')); mlw = pickle.load(open(ROOT + '/t10/mlw.pkl', 'rb'))['ml_w']
out = {}
def ortab(qbar, lo, hi, p, idx, terms, sign=1):
    q, l, h = sign * qbar[idx], sign * lo[idx], sign * hi[idx]
    l, h = np.minimum(l, h), np.maximum(l, h)
    return pd.DataFrame(dict(term=terms, OR=np.exp(q), CI_low=np.exp(l), CI_high=np.exp(h), p=p[idx]))
# A1: binary below Level 2, MI (Level 2 threshold model, sign reversed) vs complete cases
th2 = sf['thr'][2]; ix = np.arange(len(F))
R = {}
for f in glob.glob(ROOT + '/sens/res/cc_pv*.pkl'):
    nm = f.split('/')[-1][:-4]; R[(int(nm.split('_pv')[1][:2]) - 1, int(nm.split('_m')[1]) - 1)] = pickle.load(open(f, 'rb'))
js = sorted({k[0] for k in R}); ms = sorted({k[1] for k in R})
Qc = np.array([[-R[(j, m)]['thr2'][0][1:] for m in ms] for j in js]); Uc = np.array([[pl.brr_var(-R[(j, m)]['thr2'][0][1:], -R[(j, m)]['thr2'][1][:, 1:]) for m in ms] for j in js])
cc = pl.nested_pool(Qc, Uc)
a = ortab(th2['qbar'], th2['lo'], th2['hi'], th2['p'], ix, F, -1); b = ortab(cc['qbar'], cc['lo'], cc['hi'], cc['p'], ix, F)
out['A1 MI vs kasus lengkap'] = a.merge(b, on='term', suffixes=('_MI', '_CC'))
out['A5 AME (pp)'] = sf['AME']
m = ss['mlcc']
out['A6 dua tingkat CC'] = pd.DataFrame(dict(term=F, OR_one=np.exp(m['one'][0][1:]), lo_one=np.exp(m['one'][1][1:]), hi_one=np.exp(m['one'][2][1:]), p_one=m['one'][3][1:],
    OR_two=np.exp(m['two'][0][1:len(F) + 1]), lo_two=np.exp(m['two'][1][1:len(F) + 1]), hi_two=np.exp(m['two'][2][1:len(F) + 1]), p_two=m['two'][3][1:len(F) + 1]))
out['A6 ICC'] = pd.DataFrame(dict(n=[m['n']], schools=[m['G']], ICC_null=[m['icc0']], ICC_full=[m['icc1']]))
out['A7 VIF'] = pd.DataFrame(dict(term=list(sf['VIF']), VIF=list(sf['VIF'].values())))
out['A7 tanpa rasa ingin tahu'] = pd.DataFrame([(k, *v) for k, v in ss['nocur'].items()], columns=['term', 'OR', 'CI_low', 'CI_high', 'p'])
ex = sf['example']; out['A8c contoh ESCS'] = pd.DataFrame(ex).T.reset_index().rename(columns={'index': 'quantity'})
g = sf['gologit']
out['A10 gologit'] = pd.concat([ortab(g[k]['qbar'], g[k]['lo'], g[k]['hi'], g[k]['p'], ix, F).assign(threshold=t) for k, t in enumerate(('1b', '1a', 'L2'))])
c5 = sf['cert']
out['A11 guru 5 kategori'] = pd.concat([ortab(c5[k]['qbar'], c5[k]['lo'], c5[k]['hi'], c5[k]['p'], np.arange(4), ['kat1', 'kat2', 'kat3', 'kat4']).assign(threshold=t) for k, t in enumerate(('1b', '1a', 'L2'))])
C, M = sf['COR']; out['A13 korelasi'] = pd.DataFrame(M, index=C, columns=C).reset_index()
SD = sf['SD']; od = sf['ord']; rows = []
for t in SD:
    i = F.index(t); r = dict(term=t, SD=SD[t])
    r.update({f'ord_{k}': v for k, v in zip(('OR', 'lo', 'hi'), np.exp(np.array([od['qbar'][i + 3], od['lo'][i + 3], od['hi'][i + 3]]) * SD[t]))})
    for kk, lab in enumerate(('1b', '1a', 'L2')):
        p = sf['thr'][kk]; r.update({f'{lab}_{k}': v for k, v in zip(('OR', 'lo', 'hi'), np.exp(np.array([p['qbar'][i], p['lo'][i], p['hi'][i]]) * SD[t]))})
    rows.append(r)
out['A14 OR per SD'] = pd.DataFrame(rows)
out['A15 dua tingkat berbobot'] = a.merge(ortab(mlw['qbar'], mlw['lo'], mlw['hi'], mlw['p'], ix + 1, F), on='term', suffixes=('_satu', '_dua'))
out['A15 ICC'] = pd.DataFrame(dict(ICC_residual=[mlw['icc']]))
rows = []
for scn in ('S1', 'S2', 'S3', 'S4'):
    dg = pickle.load(open(ROOT + f'/rev/diag_{scn}.pkl', 'rb')); rec = dg['rec']; tr = dg['tr']; tv = np.r_[tr['escs'], tr['contrast_all']]
    q0 = np.array([x['q0'] for x in rec]); u0 = np.array([x['u0'] for x in rec]); qb = np.array([x['qbar'] for x in rec]); Tt = np.array([x['T'] for x in rec])
    for k, par in ((0, 'escs_1b'), (2, 'escs_L2'), (3, 'contr_ESCS')):
        rows.append(dict(scn=scn, par=par, n=len(rec), truth=tv[k],
            true_se_ratio=np.sqrt(u0[:, k].mean()) / q0[:, k].std(ddof=1), true_bias=q0[:, k].mean() - tv[k],
            true_cover=np.mean(np.abs(q0[:, k] - tv[k]) <= stats.t.ppf(.975, 31) * np.sqrt(u0[:, k])),
            pv_se_ratio=np.sqrt(Tt[:, k].mean()) / qb[:, k].std(ddof=1), pv_bias=qb[:, k].mean() - tv[k],
            pv_cover=np.mean(np.abs(qb[:, k] - tv[k]) <= 1.96 * np.sqrt(Tt[:, k]))))
out['A20b diagnosis'] = pd.DataFrame(rows)
f4 = sf['fig4']; lab = [(foc, e, s) for foc in ('BELONG', 'SELFREG') for e in ('P10', 'P50', 'P90') for s in ('-1SD', 'mean', '+1SD')]
out['Gambar 4 probabilitas'] = pd.DataFrame(dict(focal=[x[0] for x in lab], ESCS=[x[1] for x in lab], level=[x[2] for x in lab], pct_below_L2=f4['qbar'], lo=f4['lo'], hi=f4['hi']))
OUT = _sys.argv[1] if len(_sys.argv) > 1 else ROOT + '/outputs/Tambahan_v2.0.0_PISA2025.xlsx'
with pd.ExcelWriter(OUT) as w:
    for k, v in out.items(): v.to_excel(w, sheet_name=k[:31], index=False)
print('sheets', len(out))
