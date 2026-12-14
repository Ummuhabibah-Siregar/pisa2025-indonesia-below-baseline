"""
PISA 2025 Indonesia - analysis v2.0.0
Stage 5: combining rules for nested multiple imputation within plausible values (SAP B3.3-B3.4)
and BRR-Fay sampling variance (SAP B3.5).

Notation: estimates q[j, m, p] for PV j (outer level, N), imputation m within PV j (inner level, M),
parameter p; U[j, m, p] = BRR-Fay sampling variance of q[j, m, p].
T = Ubar + (1 + 1/N) B + (1 - 1/M) W   (Shen, 2000; Rubin, 2003; Reiter & Raghunathan, 2007)
"""
import numpy as np
from scipy import stats

FAY = 0.5


def brr_var(q, qr, fay=FAY):
    """BRR-Fay sampling variance: sum_r (q_r - q)^2 / (R (1 - k)^2). q: (P,), qr: (R, P)."""
    qr = np.atleast_2d(qr)
    return np.sum((qr - q) ** 2, axis=0) / (qr.shape[0] * (1 - fay) ** 2)


def brr_cov(q, qr, fay=FAY):
    """BRR-Fay sampling covariance matrix. q: (P,), qr: (R, P)."""
    dv = np.atleast_2d(qr) - q
    return dv.T @ dv / (dv.shape[0] * (1 - fay) ** 2)


def nested_pool(q, U):
    """q, U: arrays (N, M, P). Returns dict with qbar, Ubar, B, W, T, se, nu, df-based CI and p."""
    q = np.asarray(q, float); U = np.asarray(U, float)
    N, M = q.shape[:2]
    qbar = q.mean(axis=(0, 1))
    Ubar = U.mean(axis=(0, 1))
    qj = q.mean(axis=1)                                     # PV means (N, P)
    B = qj.var(axis=0, ddof=1)                              # between PVs
    W = q.var(axis=1, ddof=1).mean(axis=0) if M > 1 else np.zeros_like(qbar)   # within PV, between imputations
    T = Ubar + (1 + 1 / N) * B + (1 - 1 / M) * W
    with np.errstate(divide='ignore', invalid='ignore'):
        a = ((1 + 1 / N) * B / T) ** 2 / (N - 1)
        b = ((1 - 1 / M) * W / T) ** 2 / (N * (M - 1)) if M > 1 else 0.0
        nu = 1 / (a + b)
    nu = np.where(np.isfinite(nu), nu, 1e6)
    se = np.sqrt(T)
    tq = stats.t.ppf(0.975, nu)
    p = 2 * stats.t.sf(np.abs(qbar / se), nu)
    fmi_imp = (1 - 1 / M) * W / T
    fmi_pv = (1 + 1 / N) * B / T
    return dict(qbar=qbar, Ubar=Ubar, B=B, W=W, T=T, se=se, nu=nu, lo=qbar - tq * se, hi=qbar + tq * se, p=p,
                share_sampling=Ubar / T, share_pv=fmi_pv, share_imp=fmi_imp)


def nested_wald(q, Ucov, idx=None, h0=None):
    """Multivariate Wald test of q[idx] = h0 with the matrix version of T.
    q: (N, M, P); Ucov: (N, M, P, P) BRR covariance matrices. Chi-square reference if min nu >= 100, else F(k, min nu)."""
    q = np.asarray(q, float); Ucov = np.asarray(Ucov, float)
    N, M, P = q.shape
    idx = np.arange(P) if idx is None else np.asarray(idx)
    e = q[:, :, idx]
    Ubar = Ucov.mean(axis=(0, 1))[np.ix_(idx, idx)]
    qj = e.mean(axis=1)
    B = np.atleast_2d(np.cov(qj.T, ddof=1))
    W = np.mean([np.atleast_2d(np.cov(e[j].T, ddof=1)) for j in range(N)], axis=0) if M > 1 else np.zeros_like(Ubar)
    T = Ubar + (1 + 1 / N) * B + (1 - 1 / M) * W
    qbar = e.mean(axis=(0, 1)) - (0 if h0 is None else np.asarray(h0))
    stat = float(qbar @ np.linalg.solve(T, qbar))
    k = len(idx)
    nus = nested_pool(e, np.stack([np.diagonal(Ucov[j, m])[idx] for j in range(N) for m in range(M)]).reshape(N, M, k))['nu']
    numin = float(np.min(nus))
    if numin >= 100:
        return dict(stat=stat, df=k, p=float(stats.chi2.sf(stat, k)), ref='chi2', nu_min=numin)
    return dict(stat=stat / k, df=(k, numin), p=float(stats.f.sf(stat / k, k, numin)), ref='F', nu_min=numin)


def flat_rubin(q, U):
    """Ordinary Rubin rules over all N*M datasets (comparison S-h; Huang & Keller, 2025)."""
    q = np.asarray(q, float).reshape(-1, np.shape(q)[-1]); U = np.asarray(U, float).reshape(-1, np.shape(U)[-1])
    L = q.shape[0]
    qbar = q.mean(0); Ubar = U.mean(0); B = q.var(0, ddof=1)
    T = Ubar + (1 + 1 / L) * B
    r = (1 + 1 / L) * B / Ubar
    nu = (L - 1) * (1 + 1 / r) ** 2
    se = np.sqrt(T)
    return dict(qbar=qbar, T=T, se=se, nu=nu, p=2 * stats.t.sf(np.abs(qbar / se), nu))


def holm(p):
    p = np.asarray(p, float); k = len(p); o = np.argsort(p)
    adj = np.empty(k); adj[o] = np.minimum(1, np.maximum.accumulate((k - np.arange(k)) * p[o]))
    return adj
