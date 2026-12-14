"""Stage 4 diagnostics on the pilot (PV1, PV2 x 20 imputations, PMM and SMC-FCS).
Analysis models are fitted only to obtain fractions of missing information (FMI); coefficients are not reported."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, glob, pickle, json
import numpy as np, pandas as pd
import statsmodels.api as sm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv

D = DATA + '/'
P = ROOT + '/t4/pilot'
OUT = ROOT + '/t4'
stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav')
d, sidx, strata = iv.prepare(stu, sch)
w = stu.W_FSTUWT.to_numpy(float)
LAB = {'ESCS': 'ESCS', 'BELONG': 'Rasa memiliki', 'FEELSAFE': 'Rasa aman', 'FAMSUP': 'Dukungan keluarga',
       'COGABIL': 'Adaptabilitas kognitif', 'SELFREG': 'Regulasi diri', 'ENPROBS': 'Kesenangan memecahkan masalah',
       'CURIO': 'Rasa ingin tahu', 'SKIPDAY': 'Bolos sehari', 'SKIPCLS': 'Bolos sebagian pelajaran'}
V = iv.TARGETS
miss = {c: d[c].isna().to_numpy() for c in V}

def load(route, j):
    return [pickle.load(open(f, 'rb')) for f in sorted(glob.glob(f'{P}/{route}_pv{j}_m*.pkl'))]
R = {(r, j): load(r, j) for r in ('pmm', 'smc') for j in (1, 2)}
R = {k: v for k, v in R.items() if len(v) >= 2}
print({k: len(v) for k, v in R.items()})

# ---------------- 1. R-hat (Gelman-Rubin) of mean and SD of imputed values, second half of the chains
def rhat(ch):                      # ch: chains x iterations
    m, n = ch.shape
    B = n * ch.mean(1).var(ddof=1); W = ch.var(1, ddof=1).mean()
    return np.sqrt(((n - 1) / n * W + B / n) / W)

def traces(route, j):
    out = {}
    for c_i, c in enumerate(V):
        if route == 'pmm':
            arr = np.array([r['trace'][1:, c_i, :] for r in R.get((route, j), [])])         # chains x cycles x 2
        else:
            arr = np.array([[[t[c][0], t[c][1]] for t in r['trace']] for r in R.get((route, j), [])])
        out[c] = arr
    return out
rows = []
TR = {}
for (route, j) in R:
    tr = traces(route, j); TR[(route, j)] = tr
    for c in V:
        arr = tr[c]; half = arr[:, arr.shape[1] // 2:, :]
        rows.append(dict(Jalur=route.upper(), PV=j, Variabel=c, Siklus=arr.shape[1],
                         Rhat_mean=rhat(half[:, :, 0]), Rhat_sd=rhat(half[:, :, 1])))
rh = pd.DataFrame(rows)
print(rh.groupby('Jalur')[['Rhat_mean', 'Rhat_sd']].agg(['min', 'max']).round(3))

# trace figure (PV1), mean of imputed values
for route in ('pmm', 'smc'):
    if (route, 1) not in TR: continue
    tr = TR[(route, 1)]
    fig, axes = plt.subplots(2, 5, figsize=(15, 5.5), sharex=True)
    for ax, c in zip(axes.ravel(), V):
        arr = tr[c][:, :, 0]
        for ch in arr: ax.plot(np.arange(1, arr.shape[1] + 1), ch, lw=0.6, alpha=0.7)
        ax.set_title(LAB[c], fontsize=9); ax.tick_params(labelsize=7)
    fig.supxlabel('Siklus', fontsize=9); fig.supylabel('Rata-rata nilai imputasi', fontsize=9)
    fig.suptitle(f'Trace 20 rantai, {"PMM (imputasi utama)" if route == "pmm" else "SMC-FCS (RQ4)"}, PV1', fontsize=10)
    fig.tight_layout(); fig.savefig(f'{OUT}/trace_{route}.png', dpi=150); plt.close(fig)

# ---------------- 2. Observed vs imputed distributions
qs = [.05, .25, .5, .75, .95]
drows = []
for c in V:
    obs = d[c].dropna().to_numpy()
    lo, hi = obs.min(), obs.max()
    base = dict(Variabel=c, N_hilang=int(miss[c].sum()), Persen_hilang=100 * miss[c].mean())
    drows.append(dict(base, Sumber='Teramati', Mean=obs.mean(), SD=obs.std(), **{f'Q{int(q*100)}': np.quantile(obs, q) for q in qs}, Luar_rentang_pct=0.0))
    for route in ('pmm', 'smc'):
        imp = np.concatenate([r['comp'].loc[miss[c], c].to_numpy() for j in (1, 2) for r in R.get((route, j), [])])
        drows.append(dict(base, Sumber=route.upper(), Mean=imp.mean(), SD=imp.std(),
                          **{f'Q{int(q*100)}': np.quantile(imp, q) for q in qs},
                          Luar_rentang_pct=100 * np.mean((imp < lo - 1e-9) | (imp > hi + 1e-9))))
dist = pd.DataFrame(drows)
cat_rows = []
for c in ['SKIPDAY', 'SKIPCLS']:
    obs = d[c].dropna().to_numpy()
    cat_rows.append(dict(Variabel=c, Sumber='Teramati', **{f'Kategori {k}': 100 * np.mean(obs == k) for k in (0, 1, 2)}))
    for route in ('pmm', 'smc'):
        imp = np.concatenate([r['comp'].loc[miss[c], c].to_numpy() for j in (1, 2) for r in R.get((route, j), [])])
        cat_rows.append(dict(Variabel=c, Sumber=route.upper(), **{f'Kategori {k}': 100 * np.mean(imp == k) for k in (0, 1, 2)},
                             Kategori_tidak_sah=int(np.sum(~np.isin(imp, [0, 1, 2])))))
cats = pd.DataFrame(cat_rows)

fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
for ax, c in zip(axes.ravel(), V[:8]):
    obs = d[c].dropna().to_numpy()
    bins = np.linspace(min(obs.min(), -4), max(obs.max(), 3.5), 50)
    ax.hist(obs, bins=bins, density=True, histtype='stepfilled', alpha=0.35, color='0.5', label='Teramati')
    for route, col in (('pmm', '#1f77b4'), ('smc', '#d62728')):
        imp = np.concatenate([r['comp'].loc[miss[c], c].to_numpy() for j in (1, 2) for r in R.get((route, j), [])])
        ax.hist(imp, bins=bins, density=True, histtype='step', lw=1.3, color=col, label=f'Imputasi {route.upper()}')
    ax.axvline(obs.max(), color='k', lw=0.6, ls=':')
    ax.set_title(LAB[c], fontsize=9); ax.tick_params(labelsize=7)
axes[0, 0].legend(fontsize=7)
fig.suptitle('Sebaran nilai teramati dan nilai imputasi (PV1 dan PV2, 20 imputasi); garis titik = nilai maksimum teramati', fontsize=10)
fig.tight_layout(); fig.savefig(f'{OUT}/dist_obs_imp.png', dpi=150); plt.close(fig)

# ---------------- 3. Donor statistics (PMM) and SMC fallbacks
don = []
for j in (1, 2):
    for r in R[('pmm', j)]:
        for c, s in r['donor'].items():
            don.append(dict(PV=j, Variabel=c, **s))
don = pd.DataFrame(don)
donor = don.groupby('Variabel').agg(N_hilang=('n_mis', 'first'), Hilang_di_bawah_1b=('n_mis_below1b', 'mean'),
                                     Donor_unik_pct=('unique_donors', 'mean'), Pemakaian_ulang_maks=('max_reuse', 'max'),
                                     Jarak_rata2=('mean_dist', 'mean'), Jarak_bawah_1b=('mean_dist_below1b', 'mean'),
                                     Jarak_atas_1b=('mean_dist_above1b', 'mean')).reindex(V)
donor['Donor_unik_pct'] = 100 * donor['Donor_unik_pct'] / donor['N_hilang']
fb = pd.DataFrame([r['fallback'] for j in (1, 2) for r in R.get(('smc', j), [])]).sum()
secs = {k: np.mean([r['sec'] for r in v]) for k, v in R.items()}

# ---------------- 4. FMI and number of imputations (von Hippel, 2020); coefficients are not reported
SCH = iv.SCHOOL
def design(comp):
    cols = {}
    for c in ['ESCS', 'MALE', 'BELONG', 'FEELSAFE', 'FAMSUP']: cols[c] = comp[c].to_numpy(float)
    for c, lab in [('SKIPDAY', 'SKIP_DAY'), ('SKIPCLS', 'SKIP_CLASS')]:
        cols[lab + '_1'] = (comp[c] == 1).astype(float).to_numpy(); cols[lab + '_2'] = (comp[c] == 2).astype(float).to_numpy()
    for c in ['COGABIL', 'SELFREG', 'ENPROBS', 'CURIO']: cols[c] = comp[c].to_numpy(float)
    cols['SCH_ESCS'] = iv.school_mean(comp.ESCS.to_numpy(float), sidx)
    for c in SCH: cols[c] = comp[c].to_numpy(float)
    return pd.DataFrame(cols)

def fit(y, X):
    m = sm.GLM(y, sm.add_constant(X), family=sm.families.Binomial(), var_weights=w / w.mean())
    r = m.fit(cov_type='cluster', cov_kwds={'groups': sidx})
    return r.params.to_numpy(), r.bse.to_numpy() ** 2, list(r.params.index)

fmi_rows = []
for route, models in (('pmm', ['1b', '1a', 'L2']), ('smc', ['RQ4'])):
    for j in (1, 2):
        if (route, j) not in R: continue
        pv = stu[iv.PV[j - 1]].to_numpy(float)
        for mod in models:
            ests, vars_ = [], []
            for r in R[(route, j)]:
                X = design(r['comp'])
                if mod == 'RQ4':
                    X['BELONGxESCS'] = X.BELONG * X.ESCS; X['SELFREGxESCS'] = X.SELFREG * X.ESCS; X['CURIOxESCS'] = X.CURIO * X.ESCS
                    y = (pv < iv.CUTS3[2]).astype(float)
                else:
                    y = (pv >= iv.CUTS3[['1b', '1a', 'L2'].index(mod)]).astype(float)
                b, v, names = fit(y, X); ests.append(b); vars_.append(v)
            ests, vars_ = np.array(ests), np.array(vars_)
            Mn = len(ests); B = ests.var(0, ddof=1); U = vars_.mean(0)
            fmi = (1 + 1 / Mn) * B / (U + (1 + 1 / Mn) * B)
            for k, nm in enumerate(names):
                if nm == 'const': continue
                fmi_rows.append(dict(Jalur=route.upper(), PV=j, Model=mod, Koefisien=nm, FMI=fmi[k]))
fmi = pd.DataFrame(fmi_rows)
lg = np.log(fmi.FMI / (1 - fmi.FMI))
fmi['FMI_atas95'] = 1 / (1 + np.exp(-(lg + 1.96 * np.sqrt(2 / 20))))
CV = 0.05
fmi['M_perlu'] = 1 + 0.5 * (fmi.FMI_atas95 / CV) ** 2
summ = fmi.groupby(['Jalur', 'Model']).agg(FMI_median=('FMI', 'median'), FMI_maks=('FMI', 'max'),
                                           FMI_atas_maks=('FMI_atas95', 'max'), M_perlu_maks=('M_perlu', 'max')).reset_index()
worst = fmi.sort_values('M_perlu', ascending=False).head(8)[['Jalur', 'PV', 'Model', 'Koefisien', 'FMI', 'FMI_atas95', 'M_perlu']]
print(summ.round(3)); print(worst.round(3))

with pd.ExcelWriter(f'{OUT}/Diagnostik_Tahap4_PISA2025.xlsx') as xw:
    rh.to_excel(xw, 'Rhat', index=False); dist.to_excel(xw, 'Distribusi', index=False); cats.to_excel(xw, 'Kategori', index=False)
    donor.reset_index().to_excel(xw, 'Donor PMM', index=False); fb.rename('Kasus_cadangan').to_frame().to_excel(xw, 'SMC cadangan')
    fmi.to_excel(xw, 'FMI per koefisien', index=False); summ.to_excel(xw, 'FMI ringkasan', index=False)
json.dump(dict(rhat=rh.groupby('Jalur')[['Rhat_mean', 'Rhat_sd']].max().to_dict(), secs={f'{a}_{b}': v for (a, b), v in secs.items()},
               fallback=fb.to_dict(), fmi_summary=summ.to_dict('records'), worst=worst.to_dict('records'),
               out_of_range=dist[dist.Sumber != 'Teramati'][['Variabel', 'Sumber', 'Luar_rentang_pct']].to_dict('records'),
               donor=donor.reset_index().to_dict('records'), dist=dist.to_dict('records'), cats=cats.to_dict('records')),
          open(f'{OUT}/diag_summary.json', 'w'), indent=1, default=float)
print('DONE')
