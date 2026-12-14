"""
Stage 9: simulation with known truth (SAP B4.3, Morris et al., 2019).
A finite population mimicking PISA Indonesia is generated once per scenario; each replication draws a
two-stage school sample with unequal probabilities, builds Fay replicate weights, generates plausible
values from a main-effects conditioning model (no interactions, as in the PISA latent regression),
imposes missingness that depends on achievement, and analyses the data with four procedures.
"""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import numpy as np, pandas as pd, time, sys
from scipy.special import expit
from scipy.linalg import hadamard
sys.path.insert(0, ROOT + '/v2')
import impute_v2 as iv
import smcfcs_v2 as sv
import pool_v2 as pl

SCEN = {  # gamma_h: heteroskedasticity in ESCS (threshold-specific ESCS association); g_int: ESCS x BELONG; miss: multiplier
    'S1': dict(gamma_h=0.00, g_int=0.00, miss=1.0),
    'S2': dict(gamma_h=0.15, g_int=0.00, miss=1.0),
    'S3': dict(gamma_h=0.00, g_int=0.25, miss=1.0),
    'S4': dict(gamma_h=0.15, g_int=0.25, miss=2.0),
}
G_POP, N_PER = 4000, 40
PRED = ['ESCS', 'SCH_ESCS', 'BELONG', 'SELFREG', 'NUIS', 'MALE', 'SV']
TARGETS = ['ESCS', 'BELONG', 'SELFREG']
N_PV, M_IMP, PAIRS = 5, 5, 32
FAY = 0.5


def population(scn, seed=1):
    r = np.random.default_rng(seed); p = SCEN[scn]
    G = G_POP; n = G * N_PER; s = np.repeat(np.arange(G), N_PER)
    m = r.normal(-1.4, 0.6, G); u = r.normal(0, 0.55, G); sv_ = 0.3 * (m + 1.4) / 0.6 + r.normal(0, 0.95, G)
    escs = m[s] + r.normal(0, 0.85, n)
    ew = escs - m[s]
    belong = 0.15 * ew + r.normal(0, 0.75, n)
    selfreg = 0.10 * escs + 0.20 * belong + r.normal(0, 0.85, n)
    nuis = 0.3 * selfreg + r.normal(0, 0.95, n)
    male = (r.random(n) < 0.48).astype(float)
    eta = 0.20 * escs + 0.9 * m[s] + 0.25 * belong + 0.35 * selfreg + 0.20 * nuis + 0.10 * male + 0.15 * sv_[s] + u[s] \
        + p['g_int'] * escs * belong
    score = eta + np.exp(p['gamma_h'] * (escs + 1.4)) * r.logistic(size=n)
    df = pd.DataFrame(dict(school=s, ESCS=escs, BELONG=belong, SELFREG=selfreg, NUIS=nuis, MALE=male, SV=sv_[s], S=score))
    df['SCH_ESCS'] = df.groupby('school').ESCS.transform('mean')
    cuts = np.quantile(score, [0.12, 0.48, 0.83])
    return df, cuts, m


def fit_logit(X, y, wt, beta=None, tol=1e-9):
    wt = wt / wt.mean(); b = np.zeros(X.shape[1]) if beta is None else beta.copy()
    for _ in range(60):
        pr = expit(X @ b); g = X.T @ (wt * (y - pr)); H = X.T @ (X * (wt * pr * (1 - pr))[:, None])
        st = np.linalg.solve(H + 1e-10 * np.eye(len(b)), g); b += st
        if np.max(np.abs(st)) < tol: break
    return b


def fit_reps(X, y, Wr, b, steps=3):
    """All replicate estimates at once: Newton steps from the full-sample estimate, batched over replicates."""
    Wn = Wr / Wr.mean(0)
    B = np.repeat(b[None, :], Wr.shape[1], axis=0)                      # R x P
    for _ in range(steps):
        eta = X @ B.T                                                    # n x R
        pr = expit(eta)
        g = np.einsum('nr,np->rp', Wn * (y[:, None] - pr), X)
        H = np.einsum('nr,np,nq->rpq', Wn * pr * (1 - pr), X, X)
        B = B + np.linalg.solve(H, g[:, :, None])[:, :, 0]
    return B


def truth(df, cuts):
    X = np.column_stack([np.ones(len(df))] + [df[c].to_numpy() for c in PRED]); w = np.ones(len(df))
    th = np.array([fit_logit(X, (df.S.to_numpy() >= c).astype(float), w) for c in cuts])
    Xi = np.column_stack([X, df.ESCS * df.BELONG])
    rq4 = fit_logit(Xi, (df.S.to_numpy() < cuts[2]).astype(float), w)
    return dict(escs=th[:, 1], contrast=th[0, 1] - th[2, 1], contrast_all=th[0, 1:] - th[2, 1:], inter=rq4[-1])


def sample(df, m, scn, rep):
    """Stratified two-stage design as in PISA: schools sorted by size measure into PAIRS explicit strata,
    two schools drawn per stratum with probability proportional to size (without replacement, approx. pi = 2 x size / stratum total),
    all students of the selected schools; Fay BRR with the two schools of a stratum as the variance pair."""
    r = np.random.default_rng(10_000 + 97 * rep + {'S1': 1, 'S2': 2, 'S3': 3, 'S4': 4}[scn] * 100_003)
    G = G_POP; size = np.exp(0.35 * (m + 1.4) / 0.6)
    order = np.argsort(size); strata = np.array_split(order, PAIRS)
    sel, prob, pair, half = [], {}, {}, {}
    for h, st in enumerate(strata):
        p_ = size[st] / size[st].sum()
        two = r.choice(st, size=2, replace=False, p=p_)
        for k, sc in enumerate(two):
            sel.append(sc); prob[sc] = min(1.0, 2 * size[sc] / size[st].sum()); pair[sc] = h; half[sc] = k
    d = df[df.school.isin(sel)].copy().reset_index(drop=True)
    d['W'] = 1 / d.school.map(prob).to_numpy()
    H = hadamard(PAIRS)
    pi = d.school.map(pair).to_numpy(); hi = d.school.map(half).to_numpy()
    sign = H[:, pi].T * np.where(hi == 0, 1, -1)[:, None]
    d_rep = d.W.to_numpy()[:, None] * (1 + FAY * sign)
    _, sidx = np.unique(d.school.to_numpy(), return_inverse=True)
    return d, d_rep, sidx, r


def plausible_values(d, sidx, r, tau=0.40):
    """Observed test score y = S + e; PVs drawn from N(x'beta, s2) prior (main effects only) x likelihood."""
    sd = d.S.std(); y = d.S.to_numpy() + r.normal(0, tau * sd, len(d))
    X = np.column_stack([np.ones(len(d))] + [d[c].to_numpy() for c in PRED])
    b = np.linalg.lstsq(X, y, rcond=None)[0]; res = y - X @ b
    s2 = max(res.var() - (tau * sd) ** 2, 0.05 * res.var()); e2 = (tau * sd) ** 2
    mu = (s2 * y + e2 * (X @ b)) / (s2 + e2); v = s2 * e2 / (s2 + e2)
    return np.column_stack([mu + r.normal(0, np.sqrt(v), len(d)) for _ in range(N_PV)])


def impose_missing(d, r, mult):
    z = (d.S - d.S.mean()) / d.S.std()
    rates = dict(ESCS=0.03, BELONG=0.015, SELFREG=0.06)
    out = d.copy()
    for c, rt in rates.items():
        a = np.log(rt * mult / (1 - rt * mult))
        out.loc[r.random(len(d)) < expit(a - 0.8 * z), c] = np.nan
    return out


def school_mean(x, sidx):
    return iv.school_mean(np.asarray(x, float), sidx)


def fcs_pmm(dm, sidx, pv, r, cycles, products=True, pv_mean=False):
    cur = dm.copy(); miss = {c: dm[c].isna().to_numpy() for c in TARGETS}
    a = pv / 100 if not pv_mean else pv
    cur['A'] = a; cur['SCH_A'] = school_mean(a, sidx); cur['LOGW'] = np.log(cur.W)
    for k, c in enumerate(cuts_g): cur[f'I{k}'] = (a * (1 if pv_mean else 100) >= c).astype(float)
    cur['BL2'] = 1 - cur.I2
    for c in TARGETS:
        cur.loc[miss[c], c] = r.choice(cur.loc[~miss[c], c].to_numpy(), miss[c].sum())
    for _ in range(cycles):
        cur['SM_ESCS'] = school_mean(cur.ESCS, sidx); cur['EB'] = cur.ESCS * cur.BELONG
        cur['ExA'] = cur.ESCS * cur.A; cur['BxA'] = cur.BELONG * cur.A; cur['ExL'] = cur.ESCS * cur.BL2; cur['BxL'] = cur.BELONG * cur.BL2
        for c in TARGETS:
            if not miss[c].any(): continue
            preds = [t for t in TARGETS if t != c] + ['NUIS', 'MALE', 'SV', 'A', 'SCH_A', 'LOGW']
            if not pv_mean: preds += ['I0', 'I1', 'I2']
            if c != 'ESCS': preds.append('SM_ESCS')
            if products:
                if c == 'ESCS': preds += ['BxA', 'BxL']
                elif c == 'BELONG': preds += ['ExA', 'ExL']
                else: preds += ['EB']
            Z = np.column_stack([cur[p].to_numpy(float) for p in preds]); Z = (Z - Z.mean(0)) / Z.std(0)
            X = np.column_stack([np.ones(len(Z)), Z])
            cur.loc[miss[c], c] = iv.pmm_draw(X, cur[c].to_numpy(float), ~miss[c], miss[c], r)
            if c in ('ESCS', 'BELONG'):
                cur['EB'] = cur.ESCS * cur.BELONG; cur['ExA'] = cur.ESCS * cur.A; cur['BxA'] = cur.BELONG * cur.A
                cur['ExL'] = cur.ESCS * cur.BL2; cur['BxL'] = cur.BELONG * cur.BL2
    cur['SCH_ESCS'] = school_mean(cur.ESCS, sidx)
    return cur


def smc(dm, sidx, pv, r, cycles):
    cur = dm.copy(); miss = {c: dm[c].isna().to_numpy() for c in TARGETS}
    for c in TARGETS:
        cur.loc[miss[c], c] = r.choice(cur.loc[~miss[c], c].to_numpy(), miss[c].sum())
    cur['LOGW'] = np.log(cur.W)
    def passive(f, local=False):
        f['EB'] = f.ESCS * f.BELONG
        if not local: f['SCH_ESCS'] = school_mean(f.ESCS, sidx)
    passive(cur)
    sub = lambda f: np.column_stack([np.ones(len(f))] + [f[c].to_numpy(float) for c in PRED + ['EB', 'LOGW']])
    def cov(f, v):
        cols = [t for t in TARGETS if t != v] + ['NUIS', 'MALE', 'SV', 'LOGW'] + (['SCH_ESCS'] if v != 'ESCS' else [])
        return np.column_stack([np.ones(len(f))] + [f[c].to_numpy(float) for c in cols])
    sv.smcfcs_core(cur, miss, pv / 100, sub, cov, passive, {c: 'norm' for c in TARGETS}, r, cycles=cycles, focal='linear')
    cur['SCH_ESCS'] = school_mean(cur.ESCS, sidx)
    return cur


def analyse(frame, pvj, W, Wr, rows=None):
    """Threshold models (ESCS at 3 thresholds, all contrasts 1b - L2) and RQ4 interaction, with BRR replicates."""
    ok = np.ones(len(frame), bool) if rows is None else rows
    X = np.column_stack([np.ones(ok.sum())] + [frame[c].to_numpy(float)[ok] for c in PRED])
    est, reps = [], []
    for c in cuts_g:
        y = (pvj[ok] >= c).astype(float); b = fit_logit(X, y, W[ok])
        est.append(b); reps.append(fit_reps(X, y, Wr[ok], b))
    est = np.array(est); reps = np.array(reps)                      # 3 x P ; 3 x R x P
    q_thr = np.concatenate([est[:, 1], est[0, 1:] - est[2, 1:]])     # ESCS at 1b,1a,L2 ; contrasts 1b-L2 (7)
    r_thr = np.concatenate([reps[:, :, 1].T, reps[0, :, 1:] - reps[2, :, 1:]], axis=1)
    Xi = np.column_stack([X, frame.ESCS.to_numpy(float)[ok] * frame.BELONG.to_numpy(float)[ok]])
    y4 = (pvj[ok] < cuts_g[2]).astype(float); b4 = fit_logit(Xi, y4, W[ok])
    r4 = fit_reps(Xi, y4, Wr[ok], b4)[:, -1]
    q = np.concatenate([q_thr, [b4[-1]]]); rr = np.column_stack([r_thr, r4])
    return q, pl.brr_var(q, rr), pl.brr_cov(q, rr)


def analyse_rq4(frame, pvj, W, Wr):
    X = np.column_stack([np.ones(len(frame))] + [frame[c].to_numpy(float) for c in PRED] + [frame.ESCS.to_numpy(float) * frame.BELONG.to_numpy(float)])
    y4 = (pvj < cuts_g[2]).astype(float); b4 = fit_logit(X, y4, W)
    r4 = fit_reps(X, y4, Wr, b4)[:, -1]
    return np.array([b4[-1]]), pl.brr_var(np.array([b4[-1]]), r4[:, None])


def smc_np(dm, sidx, pv, r, cycles):
    """Numpy SMC-FCS for the simulation (normal covariate models, linear focal model on PV j)."""
    n = len(dm); A = {c: dm[c].to_numpy(float).copy() for c in TARGETS + ['NUIS', 'MALE', 'SV', 'W']}
    miss = {c: np.isnan(A[c]) for c in TARGETS}
    for c in TARGETS: A[c][miss[c]] = r.choice(A[c][~miss[c]], miss[c].sum())
    lw = np.log(A['W']); y = pv / 100
    def sub(E, B_, SE, idx=slice(None)):
        cols = [E, SE, B_, A['SELFREG'][idx] if not isinstance(idx, slice) else A['SELFREG'], ]
        return None
    for _ in range(cycles):
        se = school_mean(A['ESCS'], sidx)
        Xs = np.column_stack([np.ones(n), A['ESCS'], se, A['BELONG'], A['SELFREG'], A['NUIS'], A['MALE'], A['SV'], A['ESCS'] * A['BELONG'], lw])
        th, s2 = sv._draw_linear(Xs, y, r)
        for v in TARGETS:
            mi = miss[v]; idx = np.where(mi)[0]
            if len(idx) == 0: continue
            others = [t for t in TARGETS if t != v]
            cols = [np.ones(n)] + [A[t] for t in others] + [A['NUIS'], A['MALE'], A['SV'], lw] + ([se] if v != 'ESCS' else [])
            Xc = np.column_stack(cols)
            g, t2 = sv._draw_linear(Xc[~mi], A[v][~mi], r)
            mu = Xc[idx] @ g; out = A[v][idx].copy(); todo = np.ones(len(idx), bool)
            for _t in range(500):
                if not todo.any(): break
                w_ = np.where(todo)[0]; ii = idx[w_]
                prop = mu[w_] + r.normal(0, np.sqrt(t2), len(w_))
                E = A['ESCS'][ii].copy(); Bv = A['BELONG'][ii].copy(); Sr = A['SELFREG'][ii].copy()
                if v == 'ESCS': E = prop
                elif v == 'BELONG': Bv = prop
                else: Sr = prop
                eta = th[0] + th[1] * E + th[2] * se[ii] + th[3] * Bv + th[4] * Sr + th[5] * A['NUIS'][ii] + th[6] * A['MALE'][ii] \
                    + th[7] * A['SV'][ii] + th[8] * E * Bv + th[9] * lw[ii]
                acc = r.random(len(w_)) < np.exp(-0.5 * (y[ii] - eta) ** 2 / s2)
                out[w_[acc]] = prop[acc]; todo[w_[acc]] = False
            if todo.any(): out[todo] = mu[todo] + r.normal(0, np.sqrt(t2), todo.sum())
            A[v][idx] = out
    f = dm.copy()
    for c in TARGETS: f[c] = A[c]
    f['SCH_ESCS'] = school_mean(f.ESCS, sidx)
    return f


cuts_g = None


def one_rep(scn, rep, pop, cuts, m):
    global cuts_g
    cuts_g = cuts
    d, Wr, sidx, r = sample(pop, m, scn, rep)
    W = d.W.to_numpy()
    PVs = plausible_values(d, sidx, r)
    dm = impose_missing(d, r, SCEN[scn]['miss'])
    out = {}
    # full data (benchmark) and complete cases
    for lab, frame, rows in (('full', d, None), ('cc', dm, dm[TARGETS].notna().all(1).to_numpy())):
        if lab == 'cc':
            frame = dm.copy(); frame['SCH_ESCS'] = school_mean(frame.ESCS, sidx)   # observed school mean
            rows = rows & frame.SCH_ESCS.notna().to_numpy()
        Q, U, C = [], [], []
        for j in range(N_PV):
            q, u, c = analyse(frame, PVs[:, j], W, Wr, rows); Q.append([q]); U.append([u]); C.append([c])
        out[lab] = (np.array(Q), np.array(U), np.array(C))
    # v2.0: nested PMM (thresholds) and nested SMC (RQ4)
    Q, U, C, Q4, U4 = [], [], [], [], []
    Qp4, Up4 = [], []
    for j in range(N_PV):
        qj, uj, cj, q4j, u4j = [], [], [], [], []
        for mm in range(M_IMP):
            comp = fcs_pmm(dm, sidx, PVs[:, j], r, cycles=10)
            q, u, c = analyse(comp, PVs[:, j], W, Wr); qj.append(q); uj.append(u); cj.append(c)
            comp4 = smc_np(dm, sidx, PVs[:, j], r, cycles=15)
            q4, u4 = analyse_rq4(comp4, PVs[:, j], W, Wr); q4j.append(q4); u4j.append(u4)
        Q.append(qj); U.append(uj); C.append(cj); Q4.append(q4j); U4.append(u4j)
    out['v20'] = (np.array(Q), np.array(U), np.array(C))
    out['v20_smc4'] = (np.array(Q4), np.array(U4), None)
    # v1.3: one imputation set using the PV mean, crossed with all PVs, old nested formula (imputation outer)
    pvm = PVs.mean(1)
    Qo, Uo = [], []
    for mm in range(M_IMP):
        comp = fcs_pmm(dm, sidx, pvm, r, cycles=10, products=False, pv_mean=True)
        row_q, row_u = [], []
        for j in range(N_PV):
            q, u, _ = analyse(comp, PVs[:, j], W, Wr); row_q.append(q); row_u.append(u)
        Qo.append(row_q); Uo.append(row_u)
    out['v13'] = (np.array(Qo), np.array(Uo), None)
    return out


def summarise(out, tr):
    """Point estimate, SE, CI, coverage indicators for: ESCS at 3 thresholds, ESCS contrast 1b-L2, RQ4 interaction,
    and the global Wald test of all 7 contrasts = truth."""
    T = np.concatenate([tr['escs'], tr['contrast_all'], [tr['inter']]])
    names = ['escs_1b', 'escs_1a', 'escs_L2'] + [f'contr_{p}' for p in PRED] + ['inter']
    res = []
    for lab, (Q, U, C) in out.items():
        if lab == 'v13':   # old formula: imputation as outer level, PV inner -> transpose roles
            pr = pl.nested_pool(Q, U)          # Q: (M imputations, N PVs, P) treated as (outer=imputation)
        else:
            pr = pl.nested_pool(Q, U)
        idx = range(len(pr['qbar']))
        for k in idx:
            nm = names[k] if lab != 'v20_smc4' else 'inter'
            tv = T[names.index(nm)]
            res.append(dict(proc=lab, par=nm, est=pr['qbar'][k], se=pr['se'][k], truth=tv,
                            cover=int(pr['lo'][k] <= tv <= pr['hi'][k]), reject0=int(pr['p'][k] < 0.05)))
        if C is not None:
            wd = pl.nested_wald(Q, C, idx=list(range(3, 10)), h0=tr['contrast_all'])
            res.append(dict(proc=lab, par='wald_contrasts_eq_truth', est=wd['stat'], se=np.nan, truth=np.nan,
                            cover=int(wd['p'] >= 0.05), reject0=int(wd['p'] < 0.05)))
    return res


def smc_thr_np(dm, sidx, pv, r, cycles):
    """Numpy SMC-FCS for the threshold models (AM8): multinomial focal model of the 4 categories of PV j."""
    n = len(dm); A = {c: dm[c].to_numpy(float).copy() for c in TARGETS + ['NUIS', 'MALE', 'SV', 'W']}
    miss = {c: np.isnan(A[c]) for c in TARGETS}
    for c in TARGETS: A[c][miss[c]] = r.choice(A[c][~miss[c]], miss[c].sum())
    lw = np.log(A['W']); ycat = np.digitize(pv, cuts_g).astype(int)
    for _ in range(cycles):
        se = school_mean(A['ESCS'], sidx)
        Xs = np.column_stack([np.ones(n), A['ESCS'], se, A['BELONG'], A['SELFREG'], A['NUIS'], A['MALE'], A['SV'], lw])
        th = sv._draw_mnlogit(Xs, ycat, 4, r)
        for v in TARGETS:
            mi = miss[v]; idx = np.where(mi)[0]
            if len(idx) == 0: continue
            others = [t for t in TARGETS if t != v]
            Xc = np.column_stack([np.ones(n)] + [A[t] for t in others] + [A['NUIS'], A['MALE'], A['SV'], lw] + ([se] if v != 'ESCS' else []))
            g, t2 = sv._draw_linear(Xc[~mi], A[v][~mi], r)
            mu = Xc[idx] @ g; out = A[v][idx].copy(); todo = np.ones(len(idx), bool)
            col = {'ESCS': 1, 'BELONG': 3, 'SELFREG': 4}[v]
            for _t in range(500):
                if not todo.any(): break
                w_ = np.where(todo)[0]; ii = idx[w_]
                prop = mu[w_] + r.normal(0, np.sqrt(t2), len(w_))
                Xp = Xs[ii].copy(); Xp[:, col] = prop
                acc = r.random(len(w_)) < sv._mn_prob(Xp, th, ycat[ii])
                out[w_[acc]] = prop[acc]; todo[w_[acc]] = False
            if todo.any(): out[todo] = mu[todo] + r.normal(0, np.sqrt(t2), todo.sum())
            A[v][idx] = out; Xs[:, col] = A[v]
    f = dm.copy()
    for c in TARGETS: f[c] = A[c]
    f['SCH_ESCS'] = school_mean(f.ESCS, sidx)
    return f


def one_rep_am8(scn, rep, pop, cuts, m):
    """Same sample, PVs and missingness as one_rep (identical random stream up to imputation); new procedure only."""
    global cuts_g
    cuts_g = cuts
    d, Wr, sidx, r = sample(pop, m, scn, rep)
    W = d.W.to_numpy()
    PVs = plausible_values(d, sidx, r)
    dm = impose_missing(d, r, SCEN[scn]['miss'])
    r2 = np.random.default_rng(777_000 + 97 * rep + {'S1': 1, 'S2': 2, 'S3': 3, 'S4': 4}[scn] * 100_003)
    Q, U, C = [], [], []
    for j in range(N_PV):
        qj, uj, cj = [], [], []
        for mm in range(M_IMP):
            comp = smc_thr_np(dm, sidx, PVs[:, j], r2, cycles=15)
            q, u, c = analyse(comp, PVs[:, j], W, Wr); qj.append(q); uj.append(u); cj.append(c)
        Q.append(qj); U.append(uj); C.append(cj)
    return {'v20_smcthr': (np.array(Q), np.array(U), np.array(C))}


def _fit_ls(X, Z, y, iters=4):
    """Location-scale normal model y ~ N(X b, exp(2 Z g)) by iterated FGLS."""
    g = np.zeros(Z.shape[1])
    for _ in range(iters):
        wv = np.exp(-2 * Z @ g)
        XtW = X.T * wv; b = np.linalg.solve(XtW @ X, XtW @ y)
        r = y - X @ b
        g = np.linalg.lstsq(Z, 0.5 * (np.log(r ** 2 + 1e-12) + 1.2704), rcond=None)[0]
    wv = np.exp(-2 * Z @ g)
    Vb = np.linalg.inv((X.T * wv) @ X); Vg = 4.9348 / 4 * np.linalg.inv(Z.T @ Z)
    return b, g, Vb, Vg


def smc_ls_np(dm, sidx, pv, r, cycles):
    """Numpy SMC-FCS with a location-scale focal model for continuous PV j (candidate AM8a):
    mean and log-SD of PV j depend on the analysis predictors."""
    n = len(dm); A = {c: dm[c].to_numpy(float).copy() for c in TARGETS + ['NUIS', 'MALE', 'SV', 'W']}
    miss = {c: np.isnan(A[c]) for c in TARGETS}
    for c in TARGETS: A[c][miss[c]] = r.choice(A[c][~miss[c]], miss[c].sum())
    lw = np.log(A['W']); y = pv
    for _ in range(cycles):
        se = school_mean(A['ESCS'], sidx)
        Xs = np.column_stack([np.ones(n), A['ESCS'], se, A['BELONG'], A['SELFREG'], A['NUIS'], A['MALE'], A['SV'], lw])
        b, g, Vb, Vg = _fit_ls(Xs, Xs, y)
        b = b + np.linalg.cholesky(Vb) @ r.standard_normal(len(b)); g = g + np.linalg.cholesky(Vg) @ r.standard_normal(len(g))
        sig_floor = np.exp(np.min(Xs @ g))
        for v in TARGETS:
            mi = miss[v]; idx = np.where(mi)[0]
            if len(idx) == 0: continue
            others = [t for t in TARGETS if t != v]
            Xc = np.column_stack([np.ones(n)] + [A[t] for t in others] + [A['NUIS'], A['MALE'], A['SV'], lw] + ([se] if v != 'ESCS' else []))
            gg, t2 = sv._draw_linear(Xc[~mi], A[v][~mi], r)
            mu = Xc[idx] @ gg; out = A[v][idx].copy(); todo = np.ones(len(idx), bool)
            col = {'ESCS': 1, 'BELONG': 3, 'SELFREG': 4}[v]
            for _t in range(500):
                if not todo.any(): break
                w_ = np.where(todo)[0]; ii = idx[w_]
                prop = mu[w_] + r.normal(0, np.sqrt(t2), len(w_))
                Xp = Xs[ii].copy(); Xp[:, col] = prop
                sig = np.exp(Xp @ g); res = y[ii] - Xp @ b
                a = np.minimum(1.0, (sig_floor / sig) * np.exp(-0.5 * res ** 2 / sig ** 2))
                acc = r.random(len(w_)) < a
                out[w_[acc]] = prop[acc]; todo[w_[acc]] = False
            if todo.any(): out[todo] = mu[todo] + r.normal(0, np.sqrt(t2), todo.sum())
            A[v][idx] = out; Xs[:, col] = A[v]
    f = dm.copy()
    for c in TARGETS: f[c] = A[c]
    f['SCH_ESCS'] = school_mean(f.ESCS, sidx)
    return f


def one_rep_ls(scn, rep, pop, cuts, m):
    global cuts_g
    cuts_g = cuts
    d, Wr, sidx, r = sample(pop, m, scn, rep)
    W = d.W.to_numpy(); PVs = plausible_values(d, sidx, r); dm = impose_missing(d, r, SCEN[scn]['miss'])
    r2 = np.random.default_rng(888_000 + 97 * rep + {'S1': 1, 'S2': 2, 'S3': 3, 'S4': 4}[scn] * 100_003)
    Q, U, C = [], [], []
    for j in range(N_PV):
        qj, uj, cj = [], [], []
        for mm in range(M_IMP):
            comp = smc_ls_np(dm, sidx, PVs[:, j], r2, cycles=15)
            q, u, c = analyse(comp, PVs[:, j], W, Wr); qj.append(q); uj.append(u); cj.append(c)
        Q.append(qj); U.append(uj); C.append(cj)
    return {'v20_smcls': (np.array(Q), np.array(U), np.array(C))}
