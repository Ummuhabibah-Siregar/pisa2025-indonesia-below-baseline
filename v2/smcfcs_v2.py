"""
PISA 2025 Indonesia - analysis v2.0.0
Stage 3 (SAP v1.1, amendment 1): substantive-model-compatible FCS (SMC-FCS; Bartlett et al., 2015)
for the RQ4 interaction models.

For each plausible value j, missing covariates are imputed so that they are compatible with a focal
substantive model in which PV j is regressed on all analysis predictors, the three ESCS interactions
and the design variables (log weight, strata indicators). Continuous covariates are proposed from a
normal linear covariate model and accepted by rejection sampling; the three-category skipping items
are drawn directly from their exact conditional distribution (multinomial covariate model x substantive
model). Optionally (sensitivity), the focal model is the logistic model for being below Level 2.
"""
import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
import impute_v2 as iv

CONT = ['ESCS', 'BELONG', 'FEELSAFE', 'FAMSUP', 'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO']
CAT = ['SKIPDAY', 'SKIPCLS']


# ----------------------------------------------------------------------------------------
# Generic engine
# ----------------------------------------------------------------------------------------
def _draw_linear(X, y, rng):
    """Posterior draw (flat prior) of a normal linear regression: returns (beta, sigma2)."""
    n, p = X.shape
    XtX = X.T @ X + 1e-8 * np.eye(p)
    V = np.linalg.inv(XtX)
    b = V @ X.T @ y
    r = y - X @ b
    s2 = r @ r / rng.chisquare(n - p)
    beta = b + np.linalg.cholesky((V + V.T) / 2 * s2) @ rng.standard_normal(p)
    return beta, s2


def _fit_logit(X, y, iters=30):
    """Newton-Raphson logistic regression; returns estimate and covariance."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        W = p * (1 - p)
        H = X.T @ (X * W[:, None]) + 1e-8 * np.eye(X.shape[1])
        step = np.linalg.solve(H, X.T @ (y - p))
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    p = expit(X @ b)
    H = X.T @ (X * (p * (1 - p))[:, None]) + 1e-8 * np.eye(X.shape[1])
    return b, np.linalg.inv(H)


def _draw_logit(X, y, rng):
    b, V = _fit_logit(X, y)
    return b + np.linalg.cholesky((V + V.T) / 2) @ rng.standard_normal(len(b))


def _fit_mnlogit(X, y, K, iters=30):
    """Multinomial logit with category 0 as reference; returns estimate (K-1, p) and covariance."""
    n, p = X.shape
    B = np.zeros((K - 1, p))
    Y = np.eye(K)[y.astype(int)][:, 1:]
    for _ in range(iters):
        eta = np.c_[np.zeros(n), X @ B.T]
        P = np.exp(eta - logsumexp(eta, axis=1, keepdims=True))[:, 1:]
        g = ((Y - P).T @ X).ravel()
        H = np.zeros(((K - 1) * p, (K - 1) * p))
        for a in range(K - 1):
            for c in range(K - 1):
                w = P[:, a] * ((a == c) - P[:, c])
                H[a * p:(a + 1) * p, c * p:(c + 1) * p] = X.T @ (X * w[:, None])
        H += 1e-6 * np.eye(H.shape[0])
        step = np.linalg.solve(H, g)
        B += step.reshape(K - 1, p)
        if np.max(np.abs(step)) < 1e-8:
            break
    return B, np.linalg.inv(H)


def _draw_mnlogit(X, y, K, rng):
    B, V = _fit_mnlogit(X, y, K)
    d = np.linalg.cholesky((V + V.T) / 2 + 1e-10 * np.eye(V.shape[0])) @ rng.standard_normal(V.shape[0])
    return B + d.reshape(B.shape)


def _mn_prob(X, B, y):
    """Probability of the observed category y under a multinomial logit with reference category 0."""
    eta = np.c_[np.zeros(len(X)), X @ B.T]
    lp = eta - logsumexp(eta, axis=1, keepdims=True)
    return np.exp(lp[np.arange(len(X)), np.asarray(y, int)])


def smcfcs_core(cur, missing, outcome, sub_design, cov_design, passive, types, rng, cycles=20,
                focal='linear', max_reject=500, K_cat=3, record=None, K_out=4):
    """
    cur        : DataFrame with current (initialised) values; modified in place.
    missing    : dict {variable: boolean array of missing positions}.
    outcome    : array, outcome of the focal model (continuous for 'linear', 0/1 for 'logit').
    sub_design : function(cur) -> design matrix of the focal model (with intercept).
    cov_design : function(cur, var) -> design matrix of the covariate model for var (with intercept).
    passive    : function(cur) recomputing derived variables (products, school means).
    types      : dict {variable: 'norm' | 'cat'}.
    record     : optional dict collecting acceptance statistics.
    """
    order = [v for v in types if missing[v].any()]
    for cyc in range(cycles):
        # 1) draw the focal (substantive) model parameters given the current completed data
        Xs = sub_design(cur)
        if focal == 'linear':
            theta, s2 = _draw_linear(Xs, outcome, rng)
        elif focal == 'mnlogit':
            theta = _draw_mnlogit(Xs, outcome, K_out, rng)             # (K_out - 1) x p
        else:
            theta = _draw_logit(Xs, outcome, rng)
        for v in order:
            mis = missing[v]
            idx = np.where(mis)[0]
            Xc = cov_design(cur, v)
            if types[v] == 'norm':
                gamma, t2 = _draw_linear(Xc[~mis], cur[v].to_numpy(float)[~mis], rng)
                mu_c = Xc[idx] @ gamma
                out = cur[v].to_numpy(float)[idx].copy()
                todo = np.ones(len(idx), bool)
                tries = 0
                while todo.any() and tries < max_reject:
                    tries += 1
                    w = np.where(todo)[0]
                    prop = mu_c[w] + rng.normal(scale=np.sqrt(t2), size=len(w))
                    trial = cur.iloc[idx[w]].copy()
                    trial[v] = prop
                    passive(trial, local=True)
                    if focal == 'mnlogit':                       # P(observed category) <= 1
                        acc_p = _mn_prob(sub_design(trial), theta, outcome[idx[w]])
                    elif focal == 'linear':
                        eta = sub_design(trial) @ theta
                        acc_p = np.exp(-0.5 * (outcome[idx[w]] - eta) ** 2 / s2)
                    else:
                        eta = sub_design(trial) @ theta
                        pr = expit(eta)
                        acc_p = np.where(outcome[idx[w]] == 1, pr, 1 - pr)
                    acc = rng.random(len(w)) < acc_p
                    out[w[acc]] = prop[acc]
                    todo[w[acc]] = False
                if todo.any():                                           # rare: keep a covariate-model draw
                    w = np.where(todo)[0]
                    out[w] = mu_c[w] + rng.normal(scale=np.sqrt(t2), size=len(w))
                if record is not None:
                    record.setdefault(v, []).append(dict(cycle=cyc, rejected_fallback=int(todo.sum()), rounds=tries))
                cur.loc[cur.index[idx], v] = out
            else:                                                        # categorical: exact conditional
                B = _draw_mnlogit(Xc[~mis], cur[v].to_numpy(float)[~mis], K_cat, rng)
                eta_c = np.c_[np.zeros(len(idx)), Xc[idx] @ B.T]
                logp = eta_c - logsumexp(eta_c, axis=1, keepdims=True)
                for k in range(K_cat):
                    trial = cur.iloc[idx].copy()
                    trial[v] = float(k)
                    passive(trial, local=True)
                    if focal == 'mnlogit':
                        ll = np.log(np.clip(_mn_prob(sub_design(trial), theta, outcome[idx]), 1e-300, None))
                    elif focal == 'linear':
                        eta = sub_design(trial) @ theta
                        ll = -0.5 * (outcome[idx] - eta) ** 2 / s2
                    else:
                        eta = sub_design(trial) @ theta
                        pr = expit(eta)
                        ll = np.log(np.clip(np.where(outcome[idx] == 1, pr, 1 - pr), 1e-300, None))
                    logp[:, k] += ll
                prob = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
                u = rng.random(len(idx))[:, None]
                draw = (u > np.cumsum(prob, axis=1)).sum(1)
                cur.loc[cur.index[idx], v] = draw.astype(float)
            passive(cur, local=False)
        if record is not None:                                           # trace of imputed values per cycle
            record.setdefault('_trace', []).append(
                {v: (float(cur.loc[missing[v], v].mean()), float(cur.loc[missing[v], v].std())) for v in order})
    return cur


# ----------------------------------------------------------------------------------------
# PISA wrapper
# ----------------------------------------------------------------------------------------
ANALYSIS_TERMS = (['ESCS', 'MALE', 'BELONG', 'FEELSAFE', 'FAMSUP', 'SKIP_DAY_1-2x', 'SKIP_DAY_3x+', 'SKIP_CLASS_1-2x',
                   'SKIP_CLASS_3x+', 'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO', 'SCH_ESCS'] + iv.SCHOOL +
                  ['BELONGxESCS', 'SELFREGxESCS', 'CURIOxESCS'])


def impute_thr(d, sidx, strata_cols, pv, seed, cycles=40, record=None):
    """SMC-FCS for the threshold models (RQ1-RQ3; amendment AM8): focal model = multinomial logit of the
    4 proficiency categories of PV j on all analysis predictors (no interactions) and the design variables."""
    return impute_rq4(d, sidx, strata_cols, pv, seed, cycles=cycles, focal='mnlogit', record=record)


def impute_rq4(d, sidx, strata_cols, pv, seed, cycles=20, focal='linear', record=None):
    """One SMC-FCS completed dataset for PV j (pv = vector of PV j).
    focal = 'linear' (main: PV j continuous) or 'logit' (sensitivity: below Level 2)."""
    rng = np.random.default_rng(seed)
    cur = d.copy()
    s_obs = cur.groupby('CNTSCHID', sort=True)[iv.SCHOOL].first().reset_index()
    s_fill = iv.hotdeck_school(s_obs, rng)
    cur = cur.drop(columns=iv.SCHOOL).merge(s_fill, on='CNTSCHID', how='left')
    missing = {c: d[c].isna().to_numpy() for c in iv.TARGETS}
    for c in iv.TARGETS:
        if missing[c].any():
            cur.loc[missing[c], c] = rng.choice(cur.loc[~missing[c], c].to_numpy(), missing[c].sum())
    design_cols = ['LOGW'] + strata_cols

    def passive(frame, local=False):
        frame['BELONGxESCS'] = frame.BELONG * frame.ESCS
        frame['SELFREGxESCS'] = frame.SELFREG * frame.ESCS
        frame['CURIOxESCS'] = frame.CURIO * frame.ESCS
        for c, lab in [('SKIPDAY', 'SKIP_DAY'), ('SKIPCLS', 'SKIP_CLASS')]:
            frame[lab + '_1-2x'] = (frame[c] == 1).astype(float)
            frame[lab + '_3x+'] = (frame[c] == 2).astype(float)
        if not local:                                              # school means only for the full frame
            frame['SCH_ESCS'] = iv.school_mean(frame.ESCS.to_numpy(float), sidx)
            for v in iv.SCHMEAN_VARS:
                frame['SM_' + v] = iv.school_mean(frame[v].to_numpy(float), sidx)

    passive(cur)

    terms = [t for t in ANALYSIS_TERMS if not t.endswith('xESCS')] if focal == 'mnlogit' else ANALYSIS_TERMS

    def sub_design(frame):
        return np.column_stack([np.ones(len(frame))] + [frame[t].to_numpy(float) for t in terms + design_cols])

    def cov_design(frame, v):
        others = [c for c in iv.TARGETS if c != v and c not in CAT]
        cats = []
        for c, lab in [('SKIPDAY', 'SKIP_DAY'), ('SKIPCLS', 'SKIP_CLASS')]:
            if c != v:
                cats += [lab + '_1-2x', lab + '_3x+']
        cols = others + cats + ['MALE'] + iv.SCHOOL + design_cols + ['SM_' + s for s in iv.SCHMEAN_VARS if s != v]
        Z = np.column_stack([frame[c].to_numpy(float) for c in cols])
        return np.column_stack([np.ones(len(frame)), Z])

    if focal == 'linear':
        outcome = pv / 100.0
    elif focal == 'mnlogit':
        outcome = np.digitize(pv, iv.CUTS3).astype(float)            # 0 below 1b, 1 = 1b, 2 = 1a, 3 = Level 2+
    else:
        outcome = (pv < iv.CUTS3[2]).astype(float)
    types = {c: 'norm' for c in CONT}
    types.update({c: 'cat' for c in CAT})
    smcfcs_core(cur, missing, outcome, sub_design, cov_design, passive, types, rng, cycles=cycles,
                focal=focal, record=record)
    return cur[['CNTSCHID'] + iv.TARGETS + iv.SCHOOL + ['MALE']].copy()
