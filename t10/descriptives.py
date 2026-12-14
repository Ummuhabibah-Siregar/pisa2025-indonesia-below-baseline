"""Descriptive statistics of the article: Table 2 (weighted % per outcome category with SE),
Table 3 (weighted mean or %, weighted SD, % missing) and the data of Figure 2 (levels by group).
Observed data only, no imputation. Needs the PISA data in data/.
Usage: python descriptives.py [output.xlsx]"""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
_sys.path.insert(0, ROOT + '/main'); _sys.path.insert(0, ROOT + '/v2')
import numpy as np, pandas as pd
import analysis_v2 as A, impute_v2 as iv

D = A.Data(); d = D.d; w = D.w; Wr = D.wr; PV = D.pv; n = len(w)
CATS = ['Below 1b', 'Level 1b', 'Level 1a', 'Level 2+']
cat = np.column_stack([np.digitize(PV[:, j], iv.CUTS3) for j in range(PV.shape[1])])   # n x 10, values 0..3


def pv_brr(stat):
    """stat(weights, pv_column_index) -> vector. Returns estimate and SE (BRR-Fay k=0.5 + PV variance)."""
    est, samp = [], []
    for j in range(PV.shape[1]):
        e = stat(w, j); est.append(e)
        reps = np.array([stat(Wr[:, r], j) for r in range(Wr.shape[1])])
        samp.append(((reps - e) ** 2).sum(0) / (Wr.shape[1] * 0.25))
    est = np.array(est); m = est.mean(0); M = len(est)
    return m, np.sqrt(np.mean(samp, 0) + (1 + 1 / M) * est.var(0, ddof=1))


def shares(mask):
    return lambda ww, j: np.array([(ww * mask * (cat[:, j] == k)).sum() for k in range(4)]) / (ww * mask).sum() * 100


# Table 2
m, se = pv_brr(shares(np.ones(n)))
t2 = pd.DataFrame({'Category': CATS, 'Pct': m, 'SE': se})

# Figure 2
escs = d.ESCS.to_numpy(float); ok = ~np.isnan(escs)
o = np.argsort(escs[ok]); cw = np.cumsum(w[ok][o]) / w[ok].sum()
qcut = [escs[ok][o][np.searchsorted(cw, p)] for p in (0.25, 0.5, 0.75)]
q = np.where(ok, np.digitize(escs, qcut), -1)
groups = [('All students', np.ones(n)), ('Girls', d.MALE.to_numpy() == 0), ('Boys', d.MALE.to_numpy() == 1)]
groups += [(f'ESCS Q{k + 1}', q == k) for k in range(4)]
groups += [('Public school', d.PRIVATE.to_numpy() == 0), ('Private school', d.PRIVATE.to_numpy() == 1)]
rows = []
for g, mk in groups:
    m_, se_ = pv_brr(shares(np.asarray(mk, float)))
    for k in range(4):
        rows.append(dict(Group=g, Level=CATS[k], Pct=m_[k], SE=se_[k], n=int(np.asarray(mk, bool).sum())))
f2 = pd.DataFrame(rows)


def below2(mask):
    mask = np.asarray(mask, float)
    return lambda ww, j: np.array([(ww * mask * (cat[:, j] < 3)).sum() / (ww * mask).sum() * 100])


G = dict(groups); diffs = []
for lab, a, b in [('Boys - girls', 'Boys', 'Girls'), ('ESCS Q1 - Q4', 'ESCS Q1', 'ESCS Q4'), ('Private - public', 'Private school', 'Public school')]:
    fa, fb = below2(G[a]), below2(G[b])
    m_, se_ = pv_brr(lambda ww, j: np.concatenate([fa(ww, j), fb(ww, j), fa(ww, j) - fb(ww, j)]))
    diffs.append(dict(Comparison=lab, Below_L2_first=m_[0], Below_L2_second=m_[1], Difference_pp=m_[2], SE=se_[2],
                      CI_low=m_[2] - 1.96 * se_[2], CI_high=m_[2] + 1.96 * se_[2]))
diffs = pd.DataFrame(diffs)

# Table 3
def wmsd(x):
    x = np.asarray(x, float); ok = ~np.isnan(x); ww = w[ok]; mu = (ww * x[ok]).sum() / ww.sum()
    return mu, np.sqrt((ww * (x[ok] - mu) ** 2).sum() / ww.sum()), 100 * (~ok).mean()

rows = []
for v in ['CURIO', 'SELFREG', 'COGABIL', 'ENPROBS', 'BELONG', 'FEELSAFE', 'FAMSUP']:
    rows.append((v,) + wmsd(d[v]))
for v, lab in [('SKIPDAY', 'Skipped a whole day'), ('SKIPCLS', 'Skipped some classes')]:
    x = d[v].to_numpy(float); miss = 100 * np.isnan(x).mean()
    rows.append((lab + ', 1-2 times (%)', 100 * wmsd(np.where(np.isnan(x), np.nan, x == 1))[0], np.nan, miss))
    rows.append((lab + ', 3+ times (%)', 100 * wmsd(np.where(np.isnan(x), np.nan, x == 2))[0], np.nan, np.nan))
sm = iv.school_mean(escs, D.sidx)
rows.append(('School mean ESCS',) + wmsd(sm))
rows.append(('Private school (%)', 100 * wmsd(d.PRIVATE)[0], np.nan, wmsd(d.PRIVATE)[2]))
lt, lc = d.LOC_TOWN.to_numpy(float), d.LOC_CITY.to_numpy(float)
vil = np.where(np.isnan(lt), np.nan, (lt == 0) & (lc == 0))
rows.append(('Location: village (%)', 100 * wmsd(vil)[0], np.nan, wmsd(vil)[2]))
rows.append(('Location: small town or town (%)', 100 * wmsd(lt)[0], np.nan, np.nan))
rows.append(('Location: city or larger (%)', 100 * wmsd(lc)[0], np.nan, np.nan))
for v in ['EDUSHORT', 'STAFFSHORT', 'NEGSCLIM', 'CERT_TEACH']:
    rows.append((v,) + wmsd(d[v]))
rows.append(('ESCS',) + wmsd(escs))
rows.append(('Boys (%)', 100 * wmsd(d.MALE)[0], np.nan, wmsd(d.MALE)[2]))
t3 = pd.DataFrame(rows, columns=['Variable', 'Mean_or_pct', 'SD', 'Missing_pct'])

out = _sys.argv[1] if len(_sys.argv) > 1 else ROOT + '/outputs/Deskriptif_v2.0.0_PISA2025.xlsx'
with pd.ExcelWriter(out) as xw:
    t2.to_excel(xw, sheet_name='Tabel 2', index=False); t3.to_excel(xw, sheet_name='Tabel 3', index=False)
    f2.to_excel(xw, sheet_name='Gambar 2', index=False); diffs.to_excel(xw, sheet_name='RQ1 selisih', index=False)
    pd.DataFrame({'Kuartil ESCS (batas tertimbang)': qcut}).to_excel(xw, sheet_name='Batas kuartil', index=False)
print(t2.round(1).to_string()); print(t3.round(2).to_string()); print(f2.round(2).to_string()); print(diffs.round(2).to_string())
