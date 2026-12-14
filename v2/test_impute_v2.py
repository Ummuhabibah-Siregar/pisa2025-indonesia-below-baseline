"""Unit tests for impute_v2 (Stage 3, SAP v1). Writes test_log.json."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import json, time, sys
import numpy as np, pandas as pd
import statsmodels.api as sm
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv

D = DATA + '/'
LOG = []


def record(code, name, passed, detail):
    LOG.append(dict(code=code, test=name, passed=bool(passed), detail=detail))
    print(('LULUS ' if passed else 'GAGAL ') + code + ' ' + name + ' | ' + str(detail), flush=True)


def synth(n, rng):
    x2 = rng.normal(size=n); x1 = 0.5 * x2 + rng.normal(size=n)
    y = 1 + 0.5 * x1 + 0.3 * x2 + rng.normal(size=n)
    return x1, x2, y


# U1-U4: PMM function on synthetic data
rng = np.random.default_rng(1)
x1, x2, y = synth(2000, rng)
mis = rng.random(2000) < 0.3; obs = ~mis
X = np.column_stack([np.ones(2000), x2, y])
vals, parts = iv.pmm_draw(X, x1.copy(), obs, mis, np.random.default_rng(2), return_parts=True)
record('U1', 'Nilai imputasi selalu berasal dari nilai teramati (donor)', np.isin(vals, x1[obs]).all(),
       f'{mis.sum()} nilai diimputasi; semua ada di himpunan nilai teramati')
ok_t1 = (np.allclose(parts['yhat_obs'], X[obs] @ parts['beta_hat']) and np.allclose(parts['yhat_mis'], X[mis] @ parts['beta_dot'])
         and not np.allclose(parts['beta_hat'], parts['beta_dot']))
record('U2', 'Pencocokan Type 1: donor memakai beta_hat, kasus hilang memakai draw posterior', ok_t1,
       'yhat_obs = X_obs @ beta_hat; yhat_mis = X_mis @ beta_dot; beta_dot != beta_hat')
yo, ym = parts['yhat_obs'], parts['yhat_mis']
kth = np.sort(np.abs(yo[None, :] - ym[:, None]), axis=1)[:, iv.K_DONORS - 1]
ok_knn = np.all(parts['donor_dist'] <= kth + 1e-12)
record('U3', 'Donor terpilih termasuk 5 tetangga terdekat (dibanding pencarian menyeluruh)', ok_knn,
       f'jarak donor maksimum melebihi tetangga ke-5: {int((parts["donor_dist"] > kth + 1e-12).sum())} kasus')
Xe = X.copy(); Xe[mis, 2] = Xe[mis, 2] + 50                              # push missing cases far beyond the observed range
ve, pe = iv.pmm_draw(Xe, x1.copy(), obs, mis, np.random.default_rng(3), return_parts=True)
record('U4', 'Kasus ekstrem di luar rentang prediksi tetap mendapat donor sah', np.isin(ve, x1[obs]).all() and np.isfinite(ve).all(),
       f'{mis.sum()} kasus diprediksi jauh di luar rentang; semua mendapat donor teramati')

# U5-U6: recovery of a regression with MAR missingness on the outcome
def fcs_simple(x1m, x2, y, M, seed, cycles=10):
    out = []
    for m in range(M):
        r = np.random.default_rng(seed + m); x = x1m.copy(); mm = np.isnan(x)
        x[mm] = r.choice(x[~mm], mm.sum())
        for _ in range(cycles):
            Xd = np.column_stack([np.ones(len(x)), x2, y])
            x[mm] = iv.pmm_draw(Xd, x, ~mm, mm, r)
        out.append(x)
    return out

bias_mi, bias_cc = [], []
t0 = time.time()
for rep in range(100):
    r = np.random.default_rng(100 + rep)
    a1, a2, yy = synth(1500, r)
    p_mis = 1 / (1 + np.exp(-(-1.0 - 1.2 * (yy - yy.mean()) / yy.std())))     # MAR: low y -> more missing x1
    m_ = r.random(1500) < p_mis
    a1m = a1.copy(); a1m[m_] = np.nan
    ests = []
    for x in fcs_simple(a1m, a2, yy, 10, 5000 + 100 * rep):
        ests.append(sm.OLS(yy, sm.add_constant(np.column_stack([x, a2]))).fit().params[1])
    bias_mi.append(np.mean(ests) - 0.5)
    cc = ~m_
    bias_cc.append(sm.OLS(yy[cc], sm.add_constant(np.column_stack([a1[cc], a2[cc]]))).fit().params[1] - 0.5)
bmi, bcc = np.mean(bias_mi), np.mean(bias_cc)
mcse = np.std(bias_mi) / 10
record('U5', 'Pemulihan koefisien pada data simulasi MAR (100 replikasi, 10 imputasi)', abs(bmi) < 0.05 * 0.5 + 2 * mcse,
       f'bias relatif MI = {100 * bmi / 0.5:.1f}% (MCSE {100 * mcse / 0.5:.1f}%); kasus lengkap = {100 * bcc / 0.5:.1f}%; {time.time() - t0:.0f} dtk')


# U6: interaction recovery with and without product terms in the imputation model
def sim_inter(rep, with_products):
    r = np.random.default_rng(900 + rep); n = 2000
    x = r.normal(size=n); z = 0.3 * x + r.normal(size=n)
    y = 0.5 * x + 0.5 * z + 0.4 * x * z + r.normal(size=n)
    p_mis = 1 / (1 + np.exp(-(-1.2 - 0.8 * (y - y.mean()) / y.std())))
    mm = r.random(n) < p_mis
    zm = z.copy(); zm[mm] = np.nan
    ests = []
    for m in range(10):
        rr = np.random.default_rng(7000 + 100 * rep + m); zz = zm.copy()
        zz[mm] = rr.choice(zz[~mm], mm.sum())
        for _ in range(10):
            cols = [np.ones(n), x, y] + ([x * y] if with_products else [])
            zz[mm] = iv.pmm_draw(np.column_stack(cols), zz, ~mm, mm, rr)
        ests.append(sm.OLS(y, sm.add_constant(np.column_stack([x, zz, x * zz]))).fit().params[3])
    return np.mean(ests) - 0.4

b_with = [sim_inter(r_, True) for r_ in range(60)]
b_without = [sim_inter(r_, False) for r_ in range(60)]
record('U6', 'Interaksi pulih bila hasil kali dimasukkan ke model imputasi (60 replikasi)',
       abs(np.mean(b_with)) < abs(np.mean(b_without)) and abs(np.mean(b_with)) / 0.4 < 0.10,
       f'bias relatif interaksi: dengan hasil kali {100 * np.mean(b_with) / 0.4:.1f}%, tanpa hasil kali {100 * np.mean(b_without) / 0.4:.1f}%')

# Real data
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav')
d, sidx, strata_cols = iv.prepare(stu, sch)
cc = iv.complete_case_mask(d)
record('U7', 'Jumlah kasus lengkap dengan dummy yang benar = 12.401 siswa, 411 sekolah',
       cc.sum() == 12401 and d.CNTSCHID[cc].nunique() == 411, f'{cc.sum()} siswa, {d.CNTSCHID[cc].nunique()} sekolah')
record('U8', 'Data: 14.168 siswa, 419 sekolah, 4 strata (3 indikator), log bobot tanpa nilai kosong',
       len(d) == 14168 and d.CNTSCHID.nunique() == 419 and len(strata_cols) == 3 and d.LOGW.notna().all(),
       f'{len(d)} siswa, {d.CNTSCHID.nunique()} sekolah, strata {strata_cols}')

bad = []
for t in iv.TARGETS:
    p = iv.predictor_names(t, strata_cols)
    if t in p or any(t in q.split('x') for q in p if 'x' in q):
        bad.append(t)
    if len(p) != len(set(p)):
        bad.append(t + ' duplikat')
record('U9', 'Matriks prediktor: target tidak memprediksi dirinya sendiri, tidak ada prediktor ganda', not bad, f'masalah: {bad}' if bad else 'semua 10 target bersih')

s_obs = d.groupby('CNTSCHID', sort=True)[iv.SCHOOL].first().reset_index()
s_fill = iv.hotdeck_school(s_obs, np.random.default_rng(5))
miss_rows = np.where(s_obs[iv.SCHOOL].isna().any(axis=1))[0]
loc_ok = ((s_fill.LOC_TOWN + s_fill.LOC_CITY) <= 1).all()
record('U10', 'Hot-deck sekolah: tidak ada nilai kosong tersisa, lokasi tetap satu kategori',
       s_fill[iv.SCHOOL].notna().all().all() and loc_ok, f'{len(miss_rows)} sekolah dengan nilai kosong diisi dari donor sektor yang sama')

# smoke run on real data: PV1, 5 cycles
t0 = time.time()
comp, tr, dstat = iv.impute_one(d, sidx, strata_cols, stu.PV1MATH.to_numpy(float), seed=iv.seed_for(20261204, 0, 0), cycles=5)
sec = time.time() - t0
no_nan = comp[iv.TARGETS + iv.SCHOOL].notna().all().all()
in_obs = all(np.isin(comp.loc[d[c].isna().to_numpy(), c].to_numpy(), d[c].dropna().to_numpy()).all() for c in iv.TARGETS)
cats = set(np.unique(comp.SKIPDAY)) <= {0, 1, 2} and set(np.unique(comp.SKIPCLS)) <= {0, 1, 2}
record('U11', 'Uji jalan data asli (PV1, 5 siklus): tidak ada nilai kosong, semua dari donor teramati, kategori bolos sah',
       no_nan and in_obs and cats, f'{sec:.1f} dtk per imputasi untuk 5 siklus (perkiraan 50 siklus: {10 * sec:.0f} dtk)')
record('U12', 'Statistik donor tersimpan untuk diagnostik', len(dstat) == 10,
       {k: (v['n_mis'], v['unique_donors'], v['max_reuse']) for k, v in dstat.items()})

c1, _, _ = iv.impute_one(d, sidx, strata_cols, stu.PV1MATH.to_numpy(float), seed=11, cycles=2, trace=False)
c2, _, _ = iv.impute_one(d, sidx, strata_cols, stu.PV1MATH.to_numpy(float), seed=11, cycles=2, trace=False)
c3, _, _ = iv.impute_one(d, sidx, strata_cols, stu.PV1MATH.to_numpy(float), seed=12, cycles=2, trace=False)
record('U13', 'Reproduksibilitas: seed sama memberi hasil identik, seed berbeda memberi hasil berbeda',
       c1.equals(c2) and not c1.equals(c3), 'seed 11 dua kali identik; seed 12 berbeda')

# a school with no observed value at all on BELONG
d2 = d.copy(); sch_id = d2.CNTSCHID.iloc[0]
d2.loc[d2.CNTSCHID == sch_id, 'BELONG'] = np.nan
c4, _, _ = iv.impute_one(d2, sidx, strata_cols, stu.PV1MATH.to_numpy(float), seed=13, cycles=3, trace=False)
n_s = int((d2.CNTSCHID == sch_id).sum())
record('U14', 'Sekolah tanpa satu pun nilai teramati pada suatu variabel tetap terimputasi dengan donor sah',
       c4.loc[d2.CNTSCHID == sch_id, 'BELONG'].notna().all() and np.isin(c4.loc[d2.CNTSCHID == sch_id, 'BELONG'], d2.BELONG.dropna()).all(),
       f'{n_s} siswa di satu sekolah dikosongkan seluruhnya; semua mendapat donor dari sekolah lain')

json.dump(LOG, open(ROOT + '/v2/test_log.json', 'w'), indent=1, default=str)
print('SELESAI', sum(l['passed'] for l in LOG), 'dari', len(LOG), 'lulus')
