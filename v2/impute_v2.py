"""
PISA 2025 Indonesia - analysis v2.0.0
Stage 3: data preparation and nested multiple imputation (SAP v1, section B3).

Design: for each plausible value j (1..10), M imputations (minimum 20) are drawn with
fully conditional specification and predictive mean matching (PMM, type 1 matching,
5 donors, 50 cycles). Imputation m of PV j is analysed with PV j only.
"""
import numpy as np
import pandas as pd
import pyreadstat

PV = [f'PV{i}MATH' for i in range(1, 11)]
REP = [f'W_FSTURWT{i}' for i in range(1, 81)]
CUTS3 = [295.47, 357.77, 420.07]                     # thresholds 1b, 1a, Level 2
TARGETS = ['ESCS', 'BELONG', 'FEELSAFE', 'FAMSUP', 'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO', 'SKIPDAY', 'SKIPCLS']
SCHMEAN_VARS = ['ESCS', 'BELONG', 'FEELSAFE', 'FAMSUP']
SCHOOL = ['PRIVATE', 'LOC_TOWN', 'LOC_CITY', 'EDUSHORT', 'STAFFSHORT', 'NEGSCLIM', 'CERT_TEACH']
# interactions of the analysis model (RQ4): ESCS x BELONG, ESCS x SELFREG, ESCS x CURIO
INTER = [('ESCS', 'BELONG'), ('ESCS', 'SELFREG'), ('ESCS', 'CURIO')]
K_DONORS = 5


# ----------------------------------------------------------------------------------------
# Data preparation
# ----------------------------------------------------------------------------------------
STU_VARS = (['CNT', 'CNTSCHID', 'CNTSTUID', 'STRATUM', 'ST004D01T', 'ESCS', 'BELONG', 'FEELSAFE', 'FAMSUP',
             'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO', 'ST062Q01TA', 'ST062Q02TA'] + PV + ['W_FSTUWT'] + REP)
SCH_VARS = ['CNTSCHID', 'PRIVATESCH', 'SC001Q01TA', 'EDUSHORT', 'STAFFSHORT', 'NEGSCLIM', 'PROATCE']


def load(student_path, school_path, country='IDN'):
    stu, _ = pyreadstat.read_sav(student_path, usecols=STU_VARS)
    stu = stu[stu.CNT == country].reset_index(drop=True)
    sch, _ = pyreadstat.read_sav(school_path, usecols=SCH_VARS)
    sch = sch[sch.CNTSCHID.isin(stu.CNTSCHID)].drop_duplicates('CNTSCHID').reset_index(drop=True)
    return stu, sch


def skip3(x):
    """ST062: 1 never, 2 one-two times, 3-4 three or more -> 0, 1, 2. Missing stays missing."""
    x = np.asarray(x, float)
    return np.where(np.isnan(x), np.nan, np.minimum(x - 1, 2))


def dummy(x, value):
    """Indicator x == value that keeps missing values missing (fix for the v1.3.0 complete-case bug)."""
    x = np.asarray(x, float)
    return np.where(np.isnan(x), np.nan, (x == value).astype(float))


def school_frame(sch):
    s = pd.DataFrame({'CNTSCHID': sch.CNTSCHID.to_numpy()})
    s['PRIVATE'] = dummy(sch.PRIVATESCH, 2)
    loc = sch.SC001Q01TA.to_numpy(float)
    s['LOC_TOWN'] = np.where(np.isnan(loc), np.nan, np.isin(loc, [2, 3]).astype(float))
    s['LOC_CITY'] = np.where(np.isnan(loc), np.nan, (loc >= 4).astype(float))
    for c in ['EDUSHORT', 'STAFFSHORT', 'NEGSCLIM']:
        s[c] = sch[c].to_numpy(float)
    s['CERT_TEACH'] = (sch.PROATCE.to_numpy(float) - 0.5) / 5            # band midpoints 0.1 ... 0.9
    return s


def prepare(stu, sch):
    """Analysis frame with observed (incomplete) values; nothing is imputed here."""
    d = pd.DataFrame({'CNTSCHID': stu.CNTSCHID.to_numpy()})
    d['MALE'] = dummy(stu.ST004D01T, 2)
    for c in TARGETS[:8]:
        d[c] = stu[c].to_numpy(float)
    d['SKIPDAY'] = skip3(stu.ST062Q01TA)
    d['SKIPCLS'] = skip3(stu.ST062Q02TA)
    strata = pd.get_dummies(stu.STRATUM.astype(str), prefix='STR', drop_first=True).astype(float)
    for c in strata.columns:
        d[c] = strata[c].to_numpy()
    d['LOGW'] = np.log(stu.W_FSTUWT.to_numpy(float))
    d = d.merge(school_frame(sch), on='CNTSCHID', how='left')
    _, sidx = np.unique(d.CNTSCHID.to_numpy(), return_inverse=True)
    return d, sidx, list(strata.columns)


def design_dummies(frame):
    """Dummies used by the analysis models; missing stays missing."""
    out = {}
    for c, lab in [('SKIPDAY', 'SKIP_DAY'), ('SKIPCLS', 'SKIP_CLASS')]:
        out[lab + '_1-2x'] = dummy(frame[c], 1)
        out[lab + '_3x+'] = dummy(frame[c], 2)
    return out


def complete_case_mask(d):
    cols = TARGETS + SCHOOL + ['MALE']
    X = np.column_stack([d[c].to_numpy(float) for c in cols] + list(design_dummies(d).values()))
    return ~np.isnan(X).any(1)


# ----------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------
def school_mean(x, sidx):
    """NaN-aware unweighted school mean, returned at student level."""
    ok = ~np.isnan(x)
    s = np.bincount(sidx[ok], weights=x[ok], minlength=sidx.max() + 1)
    n = np.bincount(sidx[ok], minlength=sidx.max() + 1)
    m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return m[sidx]


def hotdeck_school(s_frame, rng):
    """Fill the few missing school values from a random donor school of the same sector (public/private)."""
    s = s_frame.copy()
    for i in np.where(s[SCHOOL].isna().any(axis=1))[0]:
        for c in SCHOOL:
            if np.isnan(s.loc[i, c]):
                pool = s.index[(s.PRIVATE == s.loc[i, 'PRIVATE']) & s[c].notna()]
                donor = rng.choice(pool)
                if c in ('LOC_TOWN', 'LOC_CITY'):          # location is one categorical variable
                    s.loc[i, ['LOC_TOWN', 'LOC_CITY']] = s.loc[donor, ['LOC_TOWN', 'LOC_CITY']].to_numpy()
                else:
                    s.loc[i, c] = s.loc[donor, c]
    return s


def pmm_draw(X, y, obs, mis, rng, k=K_DONORS, return_parts=False):
    """Predictive mean matching, type 1 matching (van Buuren, 2018, sec. 3.4.2; mice default):
    observed cases are predicted with the estimate beta_hat, missing cases with a posterior draw beta_dot.
    Donors are the k observed cases with the closest predictions; one is drawn at random."""
    Xo, yo = X[obs], y[obs]
    p = X.shape[1]
    XtX = Xo.T @ Xo
    XtX += 1e-5 * np.diag(np.diag(XtX)) + 1e-8 * np.eye(p)            # ridge as in mice
    V = np.linalg.inv(XtX)
    beta_hat = V @ Xo.T @ yo
    resid = yo - Xo @ beta_hat
    sigma2_dot = resid @ resid / rng.chisquare(obs.sum() - p)
    beta_dot = beta_hat + np.linalg.cholesky((V + V.T) / 2 * sigma2_dot) @ rng.standard_normal(p)
    yhat_obs = Xo @ beta_hat                                            # type 1: beta_hat for donors
    yhat_mis = X[mis] @ beta_dot                                        # posterior draw for missing cases
    order = np.argsort(yhat_obs, kind='stable')
    so = yhat_obs[order]
    n_obs = len(so)
    if n_obs < 2 * k:
        raise ValueError('fewer observed cases than 2 x donors')
    pos = np.searchsorted(so, yhat_mis)
    # window of 2k consecutive sorted observed cases that always contains the k nearest ones;
    # at the edges the window is shifted inwards (never clipped), so all candidates are distinct
    lo = np.clip(pos - k, 0, n_obs - 2 * k)
    cand = lo[:, None] + np.arange(2 * k)[None, :]
    dist = np.abs(so[cand] - yhat_mis[:, None])
    nearest = np.argsort(dist, axis=1, kind='stable')[:, :k]
    pick = nearest[np.arange(len(nearest)), rng.integers(0, k, len(nearest))]
    donor_rows = order[cand[np.arange(len(cand)), pick]]
    out = yo[donor_rows]
    if return_parts:
        return out, dict(beta_hat=beta_hat, beta_dot=beta_dot, yhat_obs=yhat_obs, yhat_mis=yhat_mis,
                         donor_rows=donor_rows, donor_dist=np.abs(yhat_obs[donor_rows] - yhat_mis))
    return out


def predictor_names(target, strata_cols):
    """Predictor list for one target variable (SAP B3.2)."""
    preds = [t for t in TARGETS if t != target]
    preds += ['MALE', 'PVJ', 'I_1B', 'I_1A', 'I_L2', 'SCH_PVJ', 'LOGW'] + strata_cols + SCHOOL
    preds += ['SM_' + v for v in SCHMEAN_VARS if v != target]
    for a, b in INTER:
        if target not in (a, b):
            preds.append(f'{a}x{b}')                                   # passive product as predictor
    partners = [b for a, b in INTER if a == target] + [a for a, b in INTER if b == target]
    for q in partners:                                                  # target is part of an interaction
        preds += [f'{q}xPVJ', f'{q}xBL2']
    return preds


def refresh_derived(cur, sidx):
    """Recompute passive terms from the current state of the chain."""
    for v in SCHMEAN_VARS:
        cur['SM_' + v] = school_mean(cur[v].to_numpy(float), sidx)
    for a, b in INTER:
        cur[f'{a}x{b}'] = cur[a] * cur[b]
    for v in set([a for a, _ in INTER] + [b for _, b in INTER]):
        cur[f'{v}xPVJ'] = cur[v] * cur['PVJ']
        cur[f'{v}xBL2'] = cur[v] * cur['BL2']


# ----------------------------------------------------------------------------------------
# One imputation chain
# ----------------------------------------------------------------------------------------
def impute_one(d, sidx, strata_cols, pv, seed, cycles=50, trace=True, delta=None, method='pmm', fe=False):
    """One completed dataset for one plausible value.
    d: prepared frame (observed values); pv: vector of PV j; seed: integer.
    delta: optional dict {variable: shift in observed SD units} for MNAR delta-adjustment (sensitivity S-i);
           the shift is added to the imputed values after each PMM draw.
    method: 'pmm' (main) or 'norm' (sensitivity S-c: Bayesian normal-regression draws for continuous targets; the
            three-category skipping items keep PMM).
    fe: school fixed effects instead of school means (sensitivity S-b; school dummies replace SM_ and SCH_PVJ).
    Returns completed frame, trace (cycles+1 x targets x [mean, sd] of imputed values), and donor statistics."""
    rng = np.random.default_rng(seed)
    cur = d.copy()
    # school variables: hot-deck at school level, then merged to students
    s_obs = cur.groupby('CNTSCHID', sort=True)[SCHOOL].first().reset_index()
    s_fill = hotdeck_school(s_obs, rng)
    cur = cur.drop(columns=SCHOOL).merge(s_fill, on='CNTSCHID', how='left')
    # achievement information of PV j
    cur['PVJ'] = pv / 100.0
    cur['I_1B'] = (pv >= CUTS3[0]).astype(float)
    cur['I_1A'] = (pv >= CUTS3[1]).astype(float)
    cur['I_L2'] = (pv >= CUTS3[2]).astype(float)
    cur['BL2'] = 1.0 - cur['I_L2']                                      # below Level 2 (RQ4 outcome)
    cur['SCH_PVJ'] = school_mean(pv / 100.0, sidx)
    missing = {c: d[c].isna().to_numpy() for c in TARGETS}
    sd_obs = {c: np.nanstd(d[c].to_numpy(float)) for c in TARGETS}
    for c in TARGETS:                                                   # random start from observed values
        o = ~missing[c]
        if missing[c].any():
            cur.loc[missing[c], c] = rng.choice(cur.loc[o, c].to_numpy(), missing[c].sum())
    tr = np.full((cycles + 1, len(TARGETS), 2), np.nan)
    def snap(t):
        for i, c in enumerate(TARGETS):
            if missing[c].any():
                v = cur.loc[missing[c], c].to_numpy(float); tr[t, i] = v.mean(), v.std()
    snap(0)
    donor_stats = {}
    for cyc in range(cycles):
        refresh_derived(cur, sidx)
        for c in TARGETS:
            if not missing[c].any():
                continue
            preds = predictor_names(c, strata_cols)
            if fe:
                preds = [p_ for p_ in preds if not p_.startswith('SM_') and p_ != 'SCH_PVJ' and p_ not in SCHOOL]
            Z = np.column_stack([cur[p].to_numpy(float) for p in preds])
            if fe:
                Z = np.column_stack([Z, FE_DUMMIES(sidx)])
            sd = Z.std(0); sd[sd == 0] = 1
            Z = (Z - Z.mean(0)) / sd
            X = np.column_stack([np.ones(len(Z)), Z])
            y = cur[c].to_numpy(float)
            last = cyc == cycles - 1
            if method == 'norm' and c not in ('SKIPDAY', 'SKIPCLS'):
                vals, parts = norm_draw(X, y, ~missing[c], missing[c], rng), None
                last_ok = False
            else:
                res = pmm_draw(X, y, ~missing[c], missing[c], rng, return_parts=last)
                vals, parts = (res if last else (res, None))
                last_ok = last
            if delta and c in delta:
                vals = vals + delta[c] * sd_obs[c]
            cur.loc[missing[c], c] = vals
            if c in INTER_VARS:                                         # keep passive terms current within the cycle
                refresh_derived(cur, sidx)
            if last and last_ok:
                low = pv[missing[c]] < CUTS3[0]                         # missing cases below threshold 1b
                donor_stats[c] = dict(n_mis=int(missing[c].sum()), n_mis_below1b=int(low.sum()),
                                      mean_dist_below1b=float(parts['donor_dist'][low].mean()) if low.any() else np.nan,
                                      mean_dist_above1b=float(parts['donor_dist'][~low].mean()) if (~low).any() else np.nan,
                                      unique_donors=int(len(np.unique(parts['donor_rows']))),
                                      max_reuse=int(np.bincount(parts['donor_rows']).max()),
                                      mean_dist=float(parts['donor_dist'].mean()),
                                      max_dist=float(parts['donor_dist'].max()))
        if trace:
            snap(cyc + 1)
    return cur[['CNTSCHID'] + TARGETS + SCHOOL + ['MALE']].copy(), tr, donor_stats


_FE_CACHE = {}


def FE_DUMMIES(sidx):
    key = len(sidx)
    if key not in _FE_CACHE:
        G = sidx.max() + 1
        D = np.zeros((len(sidx), G - 1)); rows = np.where(sidx > 0)[0]; D[rows, sidx[rows] - 1] = 1.0
        _FE_CACHE[key] = D
    return _FE_CACHE[key]


def norm_draw(X, y, obs, mis, rng):
    """Bayesian linear-regression imputation (van Buuren, 2018, sec. 3.2; mice 'norm')."""
    Xo, yo = X[obs], y[obs]; p = X.shape[1]
    XtX = Xo.T @ Xo; XtX += 1e-5 * np.diag(np.diag(XtX)) + 1e-8 * np.eye(p)
    V = np.linalg.inv(XtX); b = V @ Xo.T @ yo; r = yo - Xo @ b
    s2 = r @ r / rng.chisquare(obs.sum() - p)
    bd = b + np.linalg.cholesky((V + V.T) / 2 * s2) @ rng.standard_normal(p)
    return X[mis] @ bd + rng.normal(0, np.sqrt(s2), mis.sum())


INTER_VARS = sorted(set([a for a, _ in INTER] + [b for _, b in INTER]))


def seed_for(base, j, m):
    """Seed of imputation m (0-based) of PV j (0-based): SAP B3.1."""
    return int(base + 1000 * (j + 1) + m)
