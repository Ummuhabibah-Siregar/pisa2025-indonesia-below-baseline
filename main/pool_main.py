"""Stage 7: pooling of all per-dataset results (nested rules, PV outer level) into the result tables of v2.0.0."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, glob, pickle, json, numpy as np, pandas as pd
from scipy import stats
sys.path.insert(0, ROOT + '/v2'); sys.path.insert(0, ROOT + '/main')
import pool_v2 as pl, analysis_v2 as A

LAB = {'ESCS': 'ESCS siswa', 'MALE': 'Laki-laki', 'BELONG': 'Rasa memiliki', 'FEELSAFE': 'Rasa aman', 'FAMSUP': 'Dukungan keluarga',
       'SKIP_DAY_1-2x': 'Bolos sehari, 1–2 kali', 'SKIP_DAY_3x+': 'Bolos sehari, 3+ kali', 'SKIP_CLASS_1-2x': 'Bolos pelajaran, 1–2 kali',
       'SKIP_CLASS_3x+': 'Bolos pelajaran, 3+ kali', 'COGABIL': 'Adaptabilitas kognitif', 'SELFREG': 'Regulasi diri',
       'ENPROBS': 'Kesenangan memecahkan masalah', 'CURIO': 'Rasa ingin tahu', 'SCH_ESCS': 'Rata-rata ESCS sekolah',
       'PRIVATE': 'Sekolah swasta', 'LOC_TOWN': 'Kota kecil atau kota', 'LOC_CITY': 'Kota besar ke atas', 'EDUSHORT': 'Kekurangan sarana',
       'STAFFSHORT': 'Kekurangan tenaga', 'NEGSCLIM': 'Iklim sekolah negatif', 'CERT_TEACH': 'Guru bersertifikat',
       'BELONGxESCS': 'ESCS × rasa memiliki', 'SELFREGxESCS': 'ESCS × regulasi diri', 'CURIOxESCS': 'ESCS × rasa ingin tahu'}
THR = ['1b', '1a', 'L2']


def load(route, N=10):
    files = sorted(glob.glob(f'{ROOT}/main/res/{route}_pv*.pkl'))
    R = {}
    for f in files:
        name = f.split('/')[-1][:-4]; j = int(name.split('_pv')[1][:2]) - 1; m = int(name.split('_m')[1]) - 1
        R[(j, m)] = pickle.load(open(f, 'rb'))
    js = sorted({k[0] for k in R}); ms = sorted({k[1] for k in R})
    full = [(j, m) for j in js for m in ms if (j, m) in R]
    # keep a balanced design: PVs with all imputations present
    js = [j for j in js if all((j, m) in R for m in ms)]
    return R, js, ms


def arr(R, js, ms, f):
    """f(res) -> (q, reps) ; returns q[N,M,P], U[N,M,P], C[N,M,P,P]"""
    Q, U, C = [], [], []
    for j in js:
        qj, uj, cj = [], [], []
        for m in ms:
            q, r = f(R[(j, m)])
            qj.append(q); uj.append(pl.brr_var(q, r)); cj.append(pl.brr_cov(q, r))
        Q.append(qj); U.append(uj); C.append(cj)
    return np.array(Q), np.array(U), np.array(C)


def table(names, Q, U, exp=True, holm=False):
    pr = pl.nested_pool(Q, U)
    t = pd.DataFrame(dict(Prediktor=[LAB.get(n, n) for n in names], Beta=pr['qbar'], SE=pr['se'], nu=pr['nu'], p=pr['p'],
                          share_imp=pr['share_imp'], share_pv=pr['share_pv']))
    if exp:
        t['OR'] = np.exp(pr['qbar']); t['CI_low'] = np.exp(pr['lo']); t['CI_high'] = np.exp(pr['hi'])
    if holm:
        t['p_Holm'] = pl.holm(t.p.to_numpy())
    return t


def main(out_xlsx=ROOT + '/main/Hasil_Utama_v2.0.0_PISA2025.xlsx'):
    out = {}; info = {}
    R, js, ms = load('pmm'); info['pmm'] = (len(js), len(ms))
    P = len(A.FULL)
    # RQ2 ordinal
    Q, U, _ = arr(R, js, ms, lambda r: r['ord'])
    out['RQ2 ordinal'] = table(['cut1', 'cut2', 'cut3'] + A.FULL, Q, U)
    # RQ3 thresholds
    for k, lab in enumerate(THR):
        Q, U, _ = arr(R, js, ms, lambda r, k=k: (r[f'thr{k}'][0][1:], r[f'thr{k}'][1][:, 1:]))
        out[f'RQ3 ambang {lab}'] = table(A.FULL, Q, U)
    # contrasts
    pairs = {'1b vs L2': (0, 2), '1a vs L2': (1, 2), '1b vs 1a': (0, 1)}
    walds = []
    for pname, (a, c) in pairs.items():
        f = lambda r, a=a, c=c: (r[f'thr{a}'][0][1:] - r[f'thr{c}'][0][1:], r[f'thr{a}'][1][:, 1:] - r[f'thr{c}'][1][:, 1:])
        Q, U, C = arr(R, js, ms, f)
        t = table(A.FULL, Q, U, holm=True); t = t.rename(columns={'OR': 'Rasio_OR'}); out[f'RQ3 kontras {pname}'] = t
        wd = pl.nested_wald(Q, C); walds.append(dict(Uji=f'Semua koefisien sama, {pname}', stat=wd['stat'], df=str(wd['df']), p=wd['p'], ref=wd['ref'], nu_min=wd['nu_min']))
    f42 = lambda r: (np.concatenate([r['thr0'][0][1:] - r['thr2'][0][1:], r['thr1'][0][1:] - r['thr2'][0][1:]]),
                     np.hstack([r['thr0'][1][:, 1:] - r['thr2'][1][:, 1:], r['thr1'][1][:, 1:] - r['thr2'][1][:, 1:]]))
    Q, U, C = arr(R, js, ms, f42); wd = pl.nested_wald(Q, C)
    walds.insert(0, dict(Uji='Global: koefisien sama di ketiga ambang (42 df)', stat=wd['stat'], df=str(wd['df']), p=wd['p'], ref=wd['ref'], nu_min=wd['nu_min']))
    out['RQ3 uji Wald'] = pd.DataFrame(walds)
    # staged ESCS models
    st = []
    for lab, terms in (('M0', A.M0), ('M1', A.M1), ('M2', A.FULL)):
        key = (lambda k: f'{lab}_thr{k}') if lab != 'M2' else (lambda k: f'thr{k}')
        row = dict(Model=lab, Prediktor=', '.join(terms) if lab != 'M2' else 'seluruh 21 prediktor')
        for k, tl in enumerate(THR):
            Q, U, _ = arr(R, js, ms, lambda r, k=k: (r[key(k)][0][1:2], r[key(k)][1][:, 1:2]))
            pr = pl.nested_pool(Q, U); row[f'OR {tl}'] = np.exp(pr['qbar'][0]); row[f'CI {tl}'] = f"[{np.exp(pr['lo'][0]):.2f}; {np.exp(pr['hi'][0]):.2f}]"; row[f'p {tl}'] = pr['p'][0]
        Q, U, _ = arr(R, js, ms, lambda r: (r[key(0)][0][1:2] - r[key(2)][0][1:2], r[key(0)][1][:, 1:2] - r[key(2)][1][:, 1:2]))
        pr = pl.nested_pool(Q, U); row['Rasio OR 1b/L2'] = np.exp(pr['qbar'][0]); row['CI rasio'] = f"[{np.exp(pr['lo'][0]):.2f}; {np.exp(pr['hi'][0]):.2f}]"; row['p rasio'] = pr['p'][0]
        st.append(row)
    out['ESCS bertahap M0-M2'] = pd.DataFrame(st)
    # RQ4 (SMC-FCS, main) and PMM (sensitivity S-d)
    for route, tag in (('smcrq4', ''), ('pmm', '_pmm')):
        RR, jj, mm = (load(route) if route != 'pmm' else (R, js, ms))
        if not jj: continue
        info[route] = (len(jj), len(mm))
        for lab, terms in (('rq4', A.INTER), ('rq4c', A.INTER_C)):
            Q, U, _ = arr(RR, jj, mm, lambda r: (r[lab + tag][0][1:], r[lab + tag][1][:, 1:]))
            out[f'RQ4 {lab}{" PMM" if tag else ""}'] = table(terms, Q, U)
        mods = []
        for mod in ['BELONG', 'SELFREG', 'CURIO']:
            Q, U, _ = arr(RR, jj, mm, lambda r: r[f'mod_{mod}{tag}'])
            pr = pl.nested_pool(Q, U)
            mods.append(dict(Moderator=LAB[mod], AME_P10_pp=100 * pr['qbar'][0], AME_P90_pp=100 * pr['qbar'][1], Selisih_pp=100 * pr['qbar'][2],
                             CI_low_pp=100 * pr['lo'][2], CI_high_pp=100 * pr['hi'][2], p=pr['p'][2]))
        out[f'RQ4 moderasi {"PMM" if tag else "SMC"}'] = pd.DataFrame(mods)
    # bracketing: SMC-FCS multinomial thresholds
    RS, jsS, msS = load('smcthr')
    if jsS:
        info['smcthr'] = (len(jsS), len(msS))
        for k, lab in enumerate(THR):
            Q, U, _ = arr(RS, jsS, msS, lambda r, k=k: (r[f'thr{k}'][0][1:], r[f'thr{k}'][1][:, 1:]))
            out[f'Pembanding SMC ambang {lab}'] = table(A.FULL, Q, U)
        Q, U, C = arr(RS, jsS, msS, lambda r: (r['thr0'][0][1:] - r['thr2'][0][1:], r['thr0'][1][:, 1:] - r['thr2'][1][:, 1:]))
        t = table(A.FULL, Q, U, holm=True).rename(columns={'OR': 'Rasio_OR'}); out['Pembanding SMC kontras 1b vs L2'] = t
        wd = pl.nested_wald(Q, C); out['Pembanding SMC Wald'] = pd.DataFrame([dict(Uji='1b vs L2, 21 df', stat=wd['stat'], p=wd['p'], ref=wd['ref'], nu_min=wd['nu_min'])])
    out['Info'] = pd.DataFrame([dict(Jalur=k, PV=v[0], Imputasi_per_PV=v[1]) for k, v in info.items()])
    with pd.ExcelWriter(out_xlsx) as xw:
        for k, v in out.items(): v.to_excel(xw, sheet_name=k[:31], index=False)
    return out, info


if __name__ == '__main__':
    out, info = main()
    print(info)
