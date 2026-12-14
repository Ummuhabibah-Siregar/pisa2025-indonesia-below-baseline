import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')
import glob, pickle, json, numpy as np, pandas as pd
rows = []
for f in glob.glob(ROOT + '/v2/sim_out/*.pkl'):
    rows += pickle.load(open(f, 'rb'))
done8 = {tuple(f.split('/')[-1][:-4].split('_')) for f in glob.glob(ROOT + '/v2/sim_out_am8/*.pkl')}
for f in glob.glob(ROOT + '/v2/sim_out_am8/*.pkl'):
    rows += pickle.load(open(f, 'rb'))
df = pd.DataFrame(rows)
df['key'] = list(zip(df.scn, df.rep.map(lambda x: f'{x:03d}')))
df = df[df.key.isin(done8)].drop(columns='key')   # only replications completed for both runs
df.loc[df.proc == 'v20_smc4', 'proc'] = 'v20_smc'
KEY = ['escs_1b', 'escs_1a', 'escs_L2', 'contr_ESCS', 'inter']
g = df[df.par.isin(KEY)].groupby(['scn', 'proc', 'par'])
s = g.agg(n=('est', 'size'), truth=('truth', 'first'), mean_est=('est', 'mean'), emp_se=('est', 'std'),
          mod_se=('se', 'mean'), cover=('cover', 'mean'), power=('reject0', 'mean')).reset_index()
s['bias'] = s.mean_est - s.truth
s['rel_bias_pct'] = 100 * s.bias / s.truth.abs()
s['se_ratio'] = s.mod_se / s.emp_se
s['cover_mcse'] = np.sqrt(s.cover * (1 - s.cover) / s.n)
s['bias_mcse'] = s.emp_se / np.sqrt(s.n)
full = s[s.proc == 'full'].set_index(['scn', 'par'])
s['diff_vs_full'] = s.apply(lambda r: r.mean_est - full.loc[(r.scn, r.par), 'mean_est'], axis=1)
s['cover_full'] = s.apply(lambda r: full.loc[(r.scn, r.par), 'cover'], axis=1)
# criteria for v2.0.0 (AM7): thresholds/contrast from v20 (PMM), interaction from v20_smc
crit = []
for scn in sorted(s.scn.unique()):
    for par in KEY:
        proc = 'v20_smc' if par == 'inter' else 'v20_smcthr'
        r = s[(s.scn == scn) & (s.proc == proc) & (s.par == par)]
        if r.empty: continue
        r = r.iloc[0]
        lim = 0.10 * abs(r.truth) if abs(r.truth) >= 0.05 else 0.02
        c1 = abs(r.diff_vs_full) <= lim
        c2 = (r.cover >= r.cover_full - 0.03) and (r.cover >= 0.90)
        crit.append(dict(scn=scn, par=par, proc=proc, truth=r.truth, diff_vs_full=r.diff_vs_full, limit=lim, bias_ok=c1,
                         cover=r.cover, cover_full=r.cover_full, cover_ok=c2, n=r.n))
crit = pd.DataFrame(crit)
# criterion 5: paired calibration of the imputation variance component
pv_ = df[df.par.isin(KEY)].pivot_table(index=['scn', 'rep', 'par'], columns='proc', values=['est', 'se']).reset_index()
c5 = []
for scn in sorted(df.scn.unique()):
    for par in KEY:
        proc = 'v20_smc' if par == 'inter' else 'v20_smcthr'
        sub = pv_[(pv_.scn == scn) & (pv_.par == par)]
        if sub.empty or ('est', proc) not in sub.columns: continue
        dlt = sub[('est', proc)] - sub[('est', 'full')]
        add = sub[('se', proc)] ** 2 - sub[('se', 'full')] ** 2
        ratio = add.mean() / dlt.var(ddof=1)
        c5.append(dict(scn=scn, par=par, proc=proc, var_diff=dlt.var(ddof=1), mean_added_var=add.mean(), ratio=ratio, ok=0.8 <= ratio <= 1.5, n=len(sub)))
c5 = pd.DataFrame(c5)
w = df[df.par == 'wald_contrasts_eq_truth'].groupby(['scn', 'proc']).agg(n=('reject0', 'size'), reject=('reject0', 'mean')).reset_index()
w['mcse'] = np.sqrt(w.reject * (1 - w.reject) / w.n)
with pd.ExcelWriter(ROOT + '/v2/Simulasi_Tahap9_AM8_PISA2025.xlsx') as xw:
    s.to_excel(xw, 'Kinerja', index=False); crit.to_excel(xw, 'Kriteria AM7', index=False); w.to_excel(xw, 'Wald kontras', index=False); c5.to_excel(xw, 'Kalibrasi imputasi', index=False)
pd.set_option('display.width', 250)
print(s[['scn', 'proc', 'par', 'n', 'truth', 'mean_est', 'rel_bias_pct', 'diff_vs_full', 'se_ratio', 'cover', 'power']].round(3).to_string())
print(crit.round(3).to_string()); print(w.round(3).to_string()); print(c5.round(3).to_string())
json.dump(dict(crit=crit.to_dict('records'), wald=w.to_dict('records'), c5=c5.to_dict('records')), open(ROOT + '/v2/sim_summary_am8.json', 'w'), default=float, indent=1)
