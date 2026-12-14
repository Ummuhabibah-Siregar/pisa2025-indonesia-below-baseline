import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import sys, glob, pickle, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, ROOT + '/v2'); sys.path.insert(0, ROOT + '/main')
import pool_v2 as pl, analysis_v2 as A, pool_main as PM

def load(prefix, base=ROOT + '/sens/res'):
    R = {}
    for f in glob.glob(f'{base}/{prefix}_pv*.pkl'):
        nm = f.split('/')[-1][:-4]; j = int(nm.split('_pv')[1][:2]) - 1; m = int(nm.split('_m')[1]) - 1
        R[(j, m)] = pickle.load(open(f, 'rb'))
    js = sorted({k[0] for k in R}); ms = sorted({k[1] for k in R})
    js = [j for j in js if all((j, m) in R for m in ms)]
    return R, js, ms

def pooled(R, js, ms, f):
    Q, U, C = PM.arr(R, js, ms, f); return pl.nested_pool(Q, U), Q, U, C

def thr_table(R, js, ms, key='thr', terms=A.FULL):
    out = {}
    for k in range(3):
        pr, *_ = pooled(R, js, ms, lambda r, k=k: (r[f'{key}{k}'][0][1:], r[f'{key}{k}'][1][:, 1:]))
        out[k] = pr
    return out

def contrast(R, js, ms, key='thr', a=0, c=2):
    pr, Q, U, C = pooled(R, js, ms, lambda r: (r[f'{key}{a}'][0][1:] - r[f'{key}{c}'][0][1:], r[f'{key}{a}'][1][:, 1:] - r[f'{key}{c}'][1][:, 1:]))
    return pr, pl.holm(pr['p']), pl.nested_wald(Q, C)

def rq4(R, js, ms, lab='rq4'):
    pr, *_ = pooled(R, js, ms, lambda r: (r[lab][0][1:], r[lab][1][:, 1:])); return pr

MAIN = load('pmm', ROOT + '/main/res'); MAIN_T = thr_table(*MAIN); MAIN_C = contrast(*MAIN)
SMC = load('smcrq4', ROOT + '/main/res')
rows, detail = [], []

def compare_thr(name, T, n_sets, terms=A.FULL, idx_map=None, C=None, R4=None, R4c=None, note=''):
    d_max, changes = 0.0, 0
    for k in range(3):
        for i, t in enumerate(terms):
            mi = A.FULL.index(t) if idx_map is None else idx_map[i]
            if mi is None: continue
            bm, pm_ = MAIN_T[k]['qbar'][mi], MAIN_T[k]['p'][mi]; bs, ps = T[k]['qbar'][i], T[k]['p'][i]
            d_max = max(d_max, abs(bs - bm)); ch = (pm_ < .05) != (ps < .05); changes += ch
            detail.append(dict(Sensitivitas=name, Ambang=PM.THR[k], Prediktor=PM.LAB.get(t, t), OR_utama=np.exp(bm), p_utama=pm_,
                               OR_sens=np.exp(bs), p_sens=ps, Berubah='Ya' if ch else ''))
    row = dict(Sensitivitas=name, Dataset=n_sets, Maks_selisih_logOR=d_max, Keputusan_berubah=changes, Catatan=note)
    if C is not None:
        pr, holm, wd = C; i = 0
        row.update(Rasio_ESCS=np.exp(pr['qbar'][i]), CI_ESCS=f"[{np.exp(pr['lo'][i]):.2f}; {np.exp(pr['hi'][i]):.2f}]", pHolm_ESCS=holm[i],
                   Wald_1b_L2_p=wd['p'])
    for lab, pr in (('BELONG', R4), ('SELFREG', R4)):
        if pr is not None:
            ix = A.INTER.index(lab + 'xESCS') + 0
            row[f'Int_{lab}'] = f"{np.exp(pr['qbar'][ix]):.2f} (p {pr['p'][ix]:.3f})"
    if R4c is not None:
        ix = A.INTER_C.index('CURIOxESCS'); row['Int_CURIO'] = f"{np.exp(R4c['qbar'][ix]):.2f} (p {R4c['p'][ix]:.3f})"
    rows.append(row)

# main reference row
compare_thr('Utama (PMM, 10 × 20)', MAIN_T, 200, C=MAIN_C, R4=rq4(*SMC), R4c=rq4(*SMC, lab='rq4c'), note='RQ4 dari SMC-FCS')
for pref, name, note in (('cc', 'S-a Kasus lengkap (n = 12.401)', 'tanpa imputasi; bias bila MAR'),
                         ('fe', 'S-b Imputasi efek tetap sekolah', 'PMM + 418 dummy sekolah + log bobot'),
                         ('norm', 'S-c Imputasi model normal', 'tanpa PMM (variabel kontinu)')):
    R = load(pref)
    if R[1]: compare_thr(name, thr_table(*R), len(R[1]) * len(R[2]), C=contrast(*R), R4=rq4(*R), R4c=rq4(*R, lab='rq4c'), note=note)
R = load('smclogit')
if R[1]: compare_thr('S-d RQ4: SMC-FCS model fokus logit', MAIN_T, len(R[1]) * len(R[2]), R4=rq4(*R), R4c=rq4(*R, lab='rq4c'), note='hanya RQ4')
pmm_r4 = pooled(*MAIN, lambda r: (r['rq4_pmm'][0][1:], r['rq4_pmm'][1][:, 1:]))[0]; pmm_r4c = pooled(*MAIN, lambda r: (r['rq4c_pmm'][0][1:], r['rq4c_pmm'][1][:, 1:]))[0]
compare_thr('S-d RQ4: imputasi PMM + hasil kali', MAIN_T, 200, R4=pmm_r4, R4c=pmm_r4c, note='hanya RQ4')
# S-e cert bands
R = load('cert')
if R[1]:
    Tc = thr_table(*R, key='cat_thr'); terms_c = A.FULL[:-1] + ['CERT_B1', 'CERT_B2', 'CERT_B3', 'CERT_B4']
    compare_thr('S-e Guru bersertifikat lima kategori', Tc, len(R[1]) * len(R[2]), terms=terms_c,
                idx_map=[A.FULL.index(t) if t in A.FULL else None for t in terms_c], C=contrast(*R, key='cat_thr'), note='koefisien lain')
    lin = []
    for k in range(3):
        Q, U, C = PM.arr(R[0], R[1], R[2], lambda r, k=k: (r[f'lin_thr{k}'][0][1:], r[f'lin_thr{k}'][1][:, 1:]))
        P = Q.shape[-1]; wd = pl.nested_wald(Q, C, idx=[P - 3, P - 2, P - 1]); lin.append(dict(Ambang=PM.THR[k], stat=wd['stat'], df=str(wd['df']), p=wd['p']))
    lin = pd.DataFrame(lin)
# S-f gologit
R = load('gologit')
if R[1]:
    G = {}
    for k in range(3):
        G[k], *_ = pooled(*R, lambda r, k=k: (r['b'][k, 1:], r['B'][:, k, 1:]))
    Cg = pooled(*R, lambda r: (r['b'][0, 1:] - r['b'][2, 1:], r['B'][:, 0, 1:] - r['B'][:, 2, 1:]))
    compare_thr('S-f Generalized ordered logit simultan', G, len(R[1]) * len(R[2]), C=(Cg[0], pl.holm(Cg[0]['p']), pl.nested_wald(Cg[1], Cg[3])),
                note=f"probabilitas bersilang (logit terpisah) maks {100 * max(r['cross_sep'] for r in R[0].values()):.2f}%")
# S-g two-level
R = load('ml')
ml = None
if R[1]:
    E = np.array([[R[0][(j, m)]['th'] for m in R[2]] for j in R[1]]); V = np.array([[np.diag(R[0][(j, m)]['V']) for m in R[2]] for j in R[1]])
    pr = pl.nested_pool(E, V); sig = np.exp(E[..., -1]).mean(); icc = sig ** 2 / (sig ** 2 + np.pi ** 2 / 3)
    ml = pd.DataFrame(dict(Prediktor=[PM.LAB[t] for t in A.FULL], OR_bawah_L2_satu_tingkat=1 / np.exp(MAIN_T[2]['qbar']), p_satu_tingkat=MAIN_T[2]['p'],
                           OR_bawah_L2_dua_tingkat=np.exp(pr['qbar'][1:-1]), p_dua_tingkat=pr['p'][1:-1]))
    ml_icc = icc
# S-h flat Rubin
Q, U, _ = PM.arr(*MAIN, lambda r: (r['thr0'][0][1:] - r['thr2'][0][1:], r['thr0'][1][:, 1:] - r['thr2'][1][:, 1:]))
fr = pl.flat_rubin(Q, U); nested = pl.nested_pool(Q, U)
flat = pd.DataFrame(dict(Prediktor=[PM.LAB[t] for t in A.FULL], Rasio_OR=np.exp(fr['qbar']), SE_nested=nested['se'], SE_datar=fr['se'],
                         p_nested=nested['p'], p_datar=fr['p'], nu_nested=nested['nu'], nu_datar=fr['nu']))
rows.append(dict(Sensitivitas='S-h Rubin datar atas 200 dataset', Dataset=200, Maks_selisih_logOR=0.0, Keputusan_berubah=int(((nested['p'] < .05) != (fr['p'] < .05)).sum()),
                 Rasio_ESCS=np.exp(fr['qbar'][0]), CI_ESCS=f"[{np.exp(fr['qbar'][0] - 1.96 * fr['se'][0]):.2f}; {np.exp(fr['qbar'][0] + 1.96 * fr['se'][0]):.2f}]",
                 pHolm_ESCS=pl.holm(fr['p'])[0], Catatan=f"rasio SE datar/nested {np.min(fr['se'] / nested['se']):.2f}–{np.max(fr['se'] / nested['se']):.2f} (kontras 1b vs L2)"))
# S-i delta adjustment
for v in ['ESCS', 'BELONG', 'SELFREG', 'CURIO', 'ALL']:
    for dl in (10, 25):
        R = load(f'd{v}{dl}')
        if R[1]: compare_thr(f'S-i Delta {"semua 4 variabel" if v == "ALL" else v} −0,{dl:02d} SD', thr_table(*R), len(R[1]) * len(R[2]), C=contrast(*R),
                             R4=rq4(*R), R4c=rq4(*R, lab='rq4c'), note='PMM; RQ4 juga PMM')
# AM5 truncation
R = load('trunc')
if R[1]: compare_thr('AM5 SMC-FCS RQ4, nilai dipotong ke rentang teramati', MAIN_T, len(R[1]) * len(R[2]), R4=rq4(*R), R4c=rq4(*R, lab='rq4c'), note='hanya RQ4')
# Quantile regression (B4.2)
R = load('qr'); qr = None
if R[1]:
    qr_rows = []
    for lab in ('M1', 'M2'):
        for k in range(3):
            pr, *_ = pooled(*R, lambda r, k=k: (r[f'{lab}_q{k}'][0][1:2], r[f'{lab}_q{k}'][1][:, 1:2]))
            qr_rows.append(dict(Model=lab, Kuantil=f"τ ≈ {np.mean([R[0][(j, 0)]['taus'][k] for j in R[1]]):.2f} (ambang {PM.THR[k]})",
                                Slope_ESCS=pr['qbar'][0], CI=f"[{pr['lo'][0]:.2f}; {pr['hi'][0]:.2f}]", p=pr['p'][0]))
        pr, *_ = pooled(*R, lambda r: (r[f'{lab}_q2'][0][1:2] - r[f'{lab}_q0'][0][1:2], r[f'{lab}_q2'][1][:, 1:2] - r[f'{lab}_q0'][1][:, 1:2]))
        qr_rows.append(dict(Model=lab, Kuantil='Selisih τ(L2) − τ(1b)', Slope_ESCS=pr['qbar'][0], CI=f"[{pr['lo'][0]:.2f}; {pr['hi'][0]:.2f}]", p=pr['p'][0]))
    qr = pd.DataFrame(qr_rows)

summ = pd.DataFrame(rows)
with pd.ExcelWriter(ROOT + '/sens/Sensitivitas_v2.0.0_PISA2025.xlsx') as xw:
    summ.to_excel(xw, 'Ringkasan', index=False); pd.DataFrame(detail).to_excel(xw, 'Rinci per koefisien', index=False)
    if qr is not None: qr.to_excel(xw, 'Regresi kuantil', index=False)
    if ml is not None: ml.to_excel(xw, 'Dua tingkat', index=False); pd.DataFrame([dict(ICC_residual=ml_icc)]).to_excel(xw, 'Dua tingkat ICC', index=False)
    flat.to_excel(xw, 'Rubin datar', index=False)
    if 'lin' in dir() or 'lin' in globals(): lin.to_excel(xw, 'Linearitas guru', index=False)
pd.set_option('display.width', 250)
print(summ.round(3).to_string())
if qr is not None: print(qr.round(3).to_string())
if ml is not None: print('ICC', round(ml_icc, 3)); print(ml.round(3).head(5).to_string())
