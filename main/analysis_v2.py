"""
PISA 2025 Indonesia - analysis v2.0.0, Stage 7 (SAP v1.3).
Per completed dataset (PV j, imputation m) all models are fitted with BRR-Fay replicates; estimates and replicate
estimates are stored so that every contrast is computed within the same replicate (paired), then pooled with nested rules.
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, os, numpy as np, pandas as pd
from scipy.special import expit
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv

BASE = ['ESCS', 'MALE', 'BELONG', 'FEELSAFE', 'FAMSUP', 'SKIP_DAY_1-2x', 'SKIP_DAY_3x+', 'SKIP_CLASS_1-2x', 'SKIP_CLASS_3x+']
DISP = ['COGABIL', 'SELFREG', 'ENPROBS', 'CURIO']
FULL = BASE + DISP + ['SCH_ESCS'] + iv.SCHOOL
INTER = FULL + ['BELONGxESCS', 'SELFREGxESCS']
INTER_C = FULL + ['CURIOxESCS']
M0 = ['ESCS', 'MALE']
M1 = ['ESCS', 'MALE', 'SCH_ESCS']
COLS = iv.TARGETS + iv.SCHOOL


def fit_logit(X, y, wt, beta=None, tol=1e-8):
    """Weighted logistic regression (Newton-Raphson), identical to notebook v1.3.0 cell 16."""
    wt = wt / wt.mean()
    if beta is None:
        p0 = np.clip(np.average(y, weights=wt), 1e-6, 1 - 1e-6)
        beta = np.zeros(X.shape[1]); beta[0] = np.log(p0 / (1 - p0))
    beta = beta.copy()
    for _ in range(50):
        p = expit(X @ beta)
        H = X.T @ ((wt * p * (1 - p))[:, None] * X)
        g = X.T @ (wt * (y - p))
        step = np.linalg.solve(H, g); beta += step
        if np.max(np.abs(step)) < tol:
            return beta
    raise RuntimeError('logit did not converge')


def fit_reps(X, y, Wr, b, steps=4):
    """All replicate logits at once: Newton steps from the full-sample estimate, batched over replicates."""
    Wn = Wr / Wr.mean(0)
    B = np.repeat(b[None, :], Wr.shape[1], axis=0)
    for _ in range(steps):
        pr = expit(X @ B.T)
        g = np.einsum('nr,np->rp', Wn * (y[:, None] - pr), X)
        H = np.einsum('nr,np,nq->rpq', Wn * pr * (1 - pr), X, X)
        B = B + np.linalg.solve(H, g[:, :, None])[:, :, 0]
    return B


def fit_ologit(X, y, wt, par=None, K=4, tol=1e-8):
    """Proportional odds, identical to notebook v1.3.0 cell 22. X without intercept; returns [cut1..cut3, b]."""
    wt = wt / wt.mean(); n, P = X.shape; T = K - 1
    if par is None:
        cum = np.array([np.average(y <= k, weights=wt) for k in range(T)])
        par = np.concatenate([np.log(cum / (1 - cum)), np.zeros(P)])
    par = par.copy()
    Ua = np.zeros((n, T + P)); Ub = np.zeros((n, T + P))
    hasA, hasB = y < T, y > 0
    Ua[np.arange(n)[hasA], y[hasA]] = 1; Ua[hasA, T:] = -X[hasA]
    Ub[np.arange(n)[hasB], y[hasB] - 1] = 1; Ub[hasB, T:] = -X[hasB]
    def parts(par):
        a, b = Ua @ par, Ub @ par
        Fa = np.where(hasA, expit(a), 1.0); Fb = np.where(hasB, expit(b), 0.0)
        return Fa, Fb, np.where(hasA, Fa * (1 - Fa), 0.0), np.where(hasB, Fb * (1 - Fb), 0.0)
    def loglik(par):
        Fa, Fb, _, _ = parts(par); return np.sum(wt * np.log(np.clip(Fa - Fb, 1e-300, None)))
    ll = loglik(par)
    for _ in range(100):
        Fa, Fb, fa, fb = parts(par)
        p = np.clip(Fa - Fb, 1e-300, None)
        dfa, dfb = fa * (1 - 2 * Fa), fb * (1 - 2 * Fb)
        dp = fa[:, None] * Ua - fb[:, None] * Ub
        g = dp.T @ (wt / p)
        H = (Ua.T @ ((wt * dfa / p)[:, None] * Ua) - Ub.T @ ((wt * dfb / p)[:, None] * Ub) - dp.T @ ((wt / p ** 2)[:, None] * dp))
        step = np.linalg.solve(-H, g); t = 1.0
        while True:
            new = par + t * step
            if np.all(np.diff(new[:T]) > 0):
                lln = loglik(new)
                if lln >= ll - 1e-10:
                    break
            t /= 2
            if t < 1e-6:
                raise RuntimeError('line search failed')
        par, ll = new, lln
        if np.max(np.abs(t * step)) < tol:
            return par
    raise RuntimeError('ordinal logit did not converge')


class Data:
    def __init__(self):
        D = DATA + '/'
        self.stu, sch = iv.load(D + 'PISA_INDONESIA.sav', D + 'CY09_MS_SCH_PUF.sav')
        self.d, self.sidx, _ = iv.prepare(self.stu, sch)
        self.w = self.stu.W_FSTUWT.to_numpy(float)
        self.wr = self.stu[iv.REP].to_numpy(float)
        self.pv = self.stu[iv.PV].to_numpy(float)
        self.male = self.d.MALE.to_numpy(float)

    def design(self, comp, terms):
        """comp: array n x len(COLS) of a completed dataset."""
        c = {k: comp[:, i] for i, k in enumerate(COLS)}
        cols = {'ESCS': c['ESCS'], 'MALE': self.male}
        for k in ['BELONG', 'FEELSAFE', 'FAMSUP', 'COGABIL', 'SELFREG', 'ENPROBS', 'CURIO']:
            cols[k] = c[k]
        for k, lab in [('SKIPDAY', 'SKIP_DAY'), ('SKIPCLS', 'SKIP_CLASS')]:
            cols[lab + '_1-2x'] = (c[k] == 1).astype(float); cols[lab + '_3x+'] = (c[k] == 2).astype(float)
        cols['SCH_ESCS'] = iv.school_mean(c['ESCS'], self.sidx)
        for k in iv.SCHOOL:
            cols[k] = c[k]
        cols['BELONGxESCS'] = cols['BELONG'] * cols['ESCS']
        cols['SELFREGxESCS'] = cols['SELFREG'] * cols['ESCS']
        cols['CURIOxESCS'] = cols['CURIO'] * cols['ESCS']
        return np.column_stack([cols[t] for t in terms])


def logit_block(D, X0, y):
    X = np.column_stack([np.ones(len(y)), X0])
    b = fit_logit(X, y, D.w)
    return b, fit_reps(X, y, D.wr, b)


def moderation(D, X0, b, B, terms, mod, sd_escs, qs):
    """AME of +1 SD ESCS on P(below Level 2) with the moderator fixed at its P10 and P90 (all students);
    returns [AME at P10, AME at P90, difference] for the estimate and each replicate."""
    out = []
    for beta in np.vstack([b[None, :], B]):
        vals = []
        for qv in qs:
            Xz = X0.copy(); Xz[:, terms.index(mod)] = qv
            Xz[:, terms.index(mod + 'xESCS')] = qv * Xz[:, terms.index('ESCS')]
            X = np.column_stack([np.ones(len(Xz)), Xz])
            X2 = X.copy(); X2[:, 1 + terms.index('ESCS')] += sd_escs
            X2[:, 1 + terms.index(mod + 'xESCS')] = qv * X2[:, 1 + terms.index('ESCS')]
            vals.append(np.average(expit(X2 @ beta) - expit(X @ beta), weights=D.w))
        out.append([vals[0], vals[1], vals[1] - vals[0]])
    out = np.array(out)
    return out[0], out[1:]


def analyse_dataset(D, route, j, comp, consts):
    """Returns dict of (estimate, replicate matrix) per model block."""
    pv = D.pv[:, j]; res = {}
    if route in ('pmm', 'smcthr'):
        X0 = D.design(comp, FULL)
        for k, cut in enumerate(iv.CUTS3):
            res[f'thr{k}'] = logit_block(D, X0, (pv >= cut).astype(float))
    if route == 'pmm':
        y4 = np.digitize(pv, iv.CUTS3)
        b = fit_ologit(X0, y4, D.w)
        res['ord'] = (b, np.array([fit_ologit(X0, y4, D.wr[:, r], par=b) for r in range(D.wr.shape[1])]))
        for lab, terms in (('M0', M0), ('M1', M1)):
            Xs = D.design(comp, terms)
            for k, cut in enumerate(iv.CUTS3):
                res[f'{lab}_thr{k}'] = logit_block(D, Xs, (pv >= cut).astype(float))
    if route in ('pmm', 'smcrq4'):
        ybl = (pv < iv.CUTS3[2]).astype(float)
        tag = '' if route == 'smcrq4' else '_pmm'
        for lab, terms, mods in (('rq4', INTER, ['BELONG', 'SELFREG']), ('rq4c', INTER_C, ['CURIO'])):
            Xi = D.design(comp, terms)
            b, B = logit_block(D, Xi, ybl)
            res[lab + tag] = (b, B)
            for mod in mods:
                qs = consts['q'][mod]
                res[f'mod_{mod}{tag}'] = moderation(D, Xi, b, B, terms, mod, consts['sd_escs'], qs)
    return res
