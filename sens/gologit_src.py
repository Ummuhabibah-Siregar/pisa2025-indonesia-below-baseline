import numpy as np
from scipy.special import expit
def fit_gologit(X, y, wt, par=None, tol=1e-8):
    """Unconstrained generalized ordered logit P(Y >= k) = F(X b_k), k = 1..3, estimated jointly by ML.
    X includes intercept. y in {0,1,2,3}. Returns 3 x P coefficient matrix."""
    wt = wt / wt.mean(); n, P = X.shape; K = 3
    if par is None:
        thr_, b_ = (lambda pp: (pp[:3], pp[3:]))(fit_ologit(X[:, 1:], y, wt))
        par = np.array([np.concatenate([[-thr_[k]], b_]) for k in range(K)])
    par = par.copy()
    Y = np.zeros((n, K + 2)); Y[np.arange(n), y] = 1
    def probs(par):
        F = np.column_stack([np.ones(n), expit(X @ par.T), np.zeros(n)])      # F_0=1, F_1..F_3, F_4=0
        p = F[np.arange(n), y] - F[np.arange(n), y + 1]
        return F, p
    def loglik(par):
        F, p = probs(par)
        return -np.inf if np.any(p <= 0) else np.sum(wt * np.log(p))
    ll = loglik(par)
    for _ in range(100):
        F, p = probs(par); f = F * (1 - F)
        g = np.zeros((n, K)); h = np.zeros((n, K, K))
        for k in range(1, K + 1):
            up = (y == k); lo = (y == k - 1)                     # F_k enters positively when y=k, negatively when y=k-1
            g[up, k - 1] += f[up, k] / p[up]; g[lo, k - 1] -= f[lo, k] / p[lo]
            h[up, k - 1, k - 1] += f[up, k] * (1 - 2 * F[up, k]) / p[up] - f[up, k] ** 2 / p[up] ** 2
            h[lo, k - 1, k - 1] += -f[lo, k] * (1 - 2 * F[lo, k]) / p[lo] - f[lo, k] ** 2 / p[lo] ** 2
        for k in range(1, K):                                    # cross terms between F_k and F_{k+1} when y = k
            m_ = (y == k); c = f[m_, k] * f[m_, k + 1] / p[m_] ** 2
            h[m_, k - 1, k] += c; h[m_, k, k - 1] += c
        G = (X.T @ (wt[:, None] * g)).T.reshape(-1)
        H = np.zeros((K * P, K * P))
        for a in range(K):
            for b in range(K):
                H[a * P:(a + 1) * P, b * P:(b + 1) * P] = X.T @ ((wt * h[:, a, b])[:, None] * X)
        step = np.linalg.solve(-H, G).reshape(K, P); t = 1.0
        while True:
            new = par + t * step; lln = loglik(new)
            if lln >= ll - 1e-10:
                break
            t /= 2
            if t < 1e-8:
                raise RuntimeError('gologit line search failed')
        par, ll = new, lln
        if np.max(np.abs(t * step)) < tol:
            return par
    raise RuntimeError('gologit did not converge')
