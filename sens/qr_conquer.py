"""Smoothed (convolution-type) quantile regression with a Gaussian kernel (Fernandes, Guerre & Horta, 2021;
He, Pan, Tan & Zhou, 2023), Newton iterations batched over BRR replicate weights."""
import numpy as np
from scipy.stats import norm

def _bw(X, y, tau):
    n, p = X.shape
    r = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    s = min(np.std(r), (np.quantile(r, .75) - np.quantile(r, .25)) / 1.349)
    return max(0.05 * s, s * ((p + np.log(n)) / n) ** 0.4)

def fit(X, y, w, tau, h=None, b=None, iters=60, tol=1e-9):
    w = w / w.mean(); h = _bw(X, y, tau) if h is None else h
    b = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)[0] if b is None else b.copy()
    for _ in range(iters):
        u = y - X @ b
        g = X.T @ (w * (tau - norm.cdf(-u / h)))
        H = X.T @ (X * (w * norm.pdf(u / h) / h)[:, None])
        st = np.linalg.solve(H, g); b += st
        if np.max(np.abs(st)) < tol: break
    return b, h

def fit_reps(X, y, Wr, tau, b, h, steps=6):
    Wn = Wr / Wr.mean(0); B = np.repeat(b[None, :], Wr.shape[1], axis=0)
    for _ in range(steps):
        U = y[:, None] - X @ B.T
        g = np.einsum('nr,np->rp', Wn * (tau - norm.cdf(-U / h)), X)
        H = np.einsum('nr,np,nq->rpq', Wn * norm.pdf(U / h) / h, X, X)
        B = B + np.linalg.solve(H, g[:, :, None])[:, :, 0]
    return B
