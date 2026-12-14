"""Stage 8 sensitivity analyses (SAP v1.3, B4.1-B4.2, AM5). Per-dataset results are stored for nested pooling."""
import os as _os, sys as _sys
ROOT = _os.environ.get('PISA_ROOT', _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
DATA = _os.environ.get('PISA_DATA', ROOT + '/data')

import sys, os, glob, time, pickle, numpy as np, pandas as pd, pyreadstat
from scipy.special import expit, logsumexp
from scipy.optimize import minimize
from scipy import sparse
sys.path.insert(0, ROOT + '/main'); sys.path.insert(0, ROOT + '/sens'); sys.path.insert(0, ROOT + '/v2')
import analysis_v2 as A, qr_conquer as Q, impute_v2 as iv
exec(open(ROOT + '/sens/gologit_src.py').read().replace('fit_ologit(', 'A.fit_ologit('))   # fit_gologit (notebook v1.3.0)
gh_x, gh_w = np.polynomial.hermite.hermgauss(60); log_ghw = np.log(gh_w / np.sqrt(np.pi))
OUT = ROOT + '/sens/res'; os.makedirs(OUT, exist_ok=True)
D = A.Data(); consts = pickle.load(open(ROOT + '/main/consts.pkl', 'rb'))
CUTS = iv.CUTS3
FULL_NOCERT = [t for t in A.FULL if t != 'CERT_TEACH']


def thr_blocks(X0, pv, rows=None):
    ok = np.ones(len(pv), bool) if rows is None else rows
    X = np.column_stack([np.ones(ok.sum()), X0[ok]]); res = {}
    for k, c in enumerate(CUTS):
        y = (pv[ok] >= c).astype(float); b = A.fit_logit(X, y, D.w[ok]); res[f'thr{k}'] = (b, A.fit_reps(X, y, D.wr[ok], b))
    return res


def rq4_blocks(comp, pv, rows=None):
    ok = np.ones(len(pv), bool) if rows is None else rows
    res = {}; y = (pv[ok] < CUTS[2]).astype(float)
    for lab, terms in (('rq4', A.INTER), ('rq4c', A.INTER_C)):
        Xi = D.design(comp, terms)[ok]; X = np.column_stack([np.ones(ok.sum()), Xi])
        b = A.fit_logit(X, y, D.w[ok]); res[lab] = (b, A.fit_reps(X, y, D.wr[ok], b))
    return res


def save(name, obj): pickle.dump(obj, open(f'{OUT}/{name}.pkl', 'wb'))


def done(name): return os.path.exists(f'{OUT}/{name}.pkl')


# ---- S-a complete cases (12,401 students; dummies keep missing values missing)
def run_cc():
    obs = D.d; comp = np.column_stack([obs[c].to_numpy(float) for c in A.COLS])
    X0 = D.design(comp, A.FULL); Xi = D.design(comp, A.INTER)
    ok = ~np.isnan(np.column_stack([comp[:, :len(iv.TARGETS) + len(iv.SCHOOL)], X0])).any(1)
    for j in range(10):
        nm = f'cc_pv{j + 1:02d}_m01'
        if done(nm): continue
        r = thr_blocks(X0, D.pv[:, j], ok); r.update(rq4_blocks(comp, D.pv[:, j], ok)); r['n'] = int(ok.sum()); save(nm, r)


# ---- S-e certified teachers as five bands, plus linearity test
def cert_design(comp, linear):
    X0 = D.design(comp, A.FULL if linear else FULL_NOCERT)
    band = np.rint(comp[:, A.COLS.index('CERT_TEACH')] * 5 + 0.5).astype(int)
    dums = [(band == k).astype(float) for k in ((2, 3, 4) if linear else (1, 2, 3, 4))]
    return np.column_stack([X0] + dums)


def run_cert_gologit_qr_ml():
    w_sch = pd.DataFrame(pyreadstat.read_sav(DATA + '/CY09_MS_SCH_PUF.sav', usecols=['CNTSCHID', 'W_NRASCHBWT'])[0])
    wss = D.stu[['CNTSCHID']].merge(w_sch, on='CNTSCHID', how='left').W_NRASCHBWT.to_numpy(float)
    sidx = D.sidx; wc = D.w / wss; ns = np.bincount(sidx); w1 = wc * (ns / np.bincount(sidx, weights=wc))[sidx]
    w2 = np.bincount(sidx, weights=wss) / ns; w2 = w2 / w2.mean()
    for j in range(10):
        pv = D.pv[:, j]
        taus = [float(np.average(pv < c, weights=D.w)) for c in CUTS]
        for m in range(5):
            comp = np.load(f'{ROOT}/main/imp/pmm_pv{j + 1:02d}_m{m + 1:02d}.npz')['X']
            nm = f'cert_pv{j + 1:02d}_m{m + 1:02d}'
            if not done(nm):
                r = {}
                for lab, lin in (('cat', False), ('lin', True)):
                    rr = thr_blocks(cert_design(comp, lin), pv); r.update({f'{lab}_{k}': v for k, v in rr.items()})
                save(nm, r)
            nm = f'gologit_pv{j + 1:02d}_m{m + 1:02d}'
            if not done(nm):
                X = np.column_stack([np.ones(len(pv)), D.design(comp, A.FULL)]); y = np.digitize(pv, CUTS)
                b = fit_gologit(X, y, D.w)
                B = np.array([fit_gologit(X, y, D.wr[:, r_], par=b) for r_ in range(D.wr.shape[1])])
                sep = np.array([A.fit_logit(X, (pv >= c).astype(float), D.w) for c in CUTS])
                Fs = expit(X @ sep.T)
                save(nm, dict(b=b, B=B, cross_sep=float(np.mean((Fs[:, 1] > Fs[:, 0]) | (Fs[:, 2] > Fs[:, 1]))),
                              maxdiff=float(np.max(np.abs(sep[:, 1:] - b[:, 1:])))))
            if m < 2:
                nm = f'qr_pv{j + 1:02d}_m{m + 1:02d}'
                if not done(nm):
                    r = {'taus': taus}
                    for lab, terms in (('M1', A.M1), ('M2', A.FULL)):
                        X = np.column_stack([np.ones(len(pv)), D.design(comp, terms)])
                        for k, tau in enumerate(taus):
                            b, h = Q.fit(X, pv, D.w, tau); r[f'{lab}_q{k}'] = (b, Q.fit_reps(X, pv, D.wr, tau, b, h))
                    save(nm, r)
                nm = f'ml_pv{j + 1:02d}_m{m + 1:02d}'
                if not done(nm):
                    X = np.column_stack([np.ones(len(pv)), D.design(comp, A.FULL)]); y = (pv < CUTS[2]).astype(float)
                    th, V = fit_ri_logit_w(X, y, sidx, w1, w2); save(nm, dict(th=th, V=V))
        print('main-based sensitivities PV', j + 1, flush=True)


def fit_ri_logit_w(X, y, g, w1_, w2_):
    """Weighted two-level random-intercept logit (pseudo-ML; Rabe-Hesketh & Skrondal, 2006), notebook v1.3.0."""
    G_ = g.max() + 1; n, P = X.shape
    S = sparse.csr_matrix((np.ones(n), (g, np.arange(n))), shape=(G_, n))
    def parts(th):
        b, ls = th[:P], th[P]; sig = np.exp(ls); bq = np.sqrt(2) * sig * gh_x
        eta = (X @ b)[:, None] + bq[None, :]
        ll = w1_[:, None] * (y[:, None] * eta - np.logaddexp(0, eta))
        Lg = S @ ll + log_ghw[None, :]; lg = logsumexp(Lg, axis=1)
        post = np.exp(Lg - lg[:, None])[g]
        r = w1_[:, None] * (y[:, None] - expit(eta)) * post
        sb = S @ (r.sum(1)[:, None] * X); sl = S @ (r @ bq)
        return lg, np.column_stack([sb, sl])
    def nll_grad(th):
        lg, sc = parts(th); return -np.sum(w2_ * lg), -(w2_[:, None] * sc).sum(0)
    b0 = A.fit_logit(X, y, w1_ * w2_[g])
    opt = minimize(nll_grad, np.concatenate([b0, [np.log(1.2)]]), jac=True, method='L-BFGS-B', options=dict(maxiter=3000, gtol=1e-7))
    th = opt.x; h = 1e-5; H = np.zeros((P + 1, P + 1))
    for k in range(P + 1):
        e_ = np.zeros(P + 1); e_[k] = h; H[k] = (nll_grad(th + e_)[1] - nll_grad(th - e_)[1]) / (2 * h)
    H = (H + H.T) / 2; Hi = np.linalg.inv(H)
    _, sc = parts(th); ws = w2_[:, None] * sc; meat = ws.T @ ws * G_ / (G_ - 1)
    return th, Hi @ meat @ Hi


# ---- AM5: SMC-FCS RQ4 datasets with imputed values truncated to the observed range
def run_trunc():
    lo = {c: np.nanmin(D.d[c]) for c in iv.TARGETS[:8]}; hi = {c: np.nanmax(D.d[c]) for c in iv.TARGETS[:8]}
    for j in range(10):
        for m in range(5):
            nm = f'trunc_pv{j + 1:02d}_m{m + 1:02d}'
            if done(nm): continue
            comp = np.load(f'{ROOT}/main/imp/smcrq4_pv{j + 1:02d}_m{m + 1:02d}.npz')['X'].copy()
            for c in lo:
                k = A.COLS.index(c); comp[:, k] = np.clip(comp[:, k], lo[c], hi[c])
            save(nm, rq4_blocks(comp, D.pv[:, j]))


# ---- imputation-based sensitivities (S-b fe, S-c norm, S-i delta, S-d smclogit)
def run_imputed():
    TOTAL = 13 * 50
    while True:
        files = sorted(glob.glob(ROOT + '/sens/imp/*.npz'))
        todo = [f for f in files if not done(os.path.basename(f)[:-4])]
        if not todo:
            if len(files) >= TOTAL and all(done(os.path.basename(f)[:-4]) for f in files): break
            time.sleep(30); continue
        for f in todo:
            nm = os.path.basename(f)[:-4]; route = nm.split('_pv')[0]; j = int(nm.split('_pv')[1][:2]) - 1
            try: comp = np.load(f)['X']
            except Exception: time.sleep(5); continue
            pv = D.pv[:, j]
            r = rq4_blocks(comp, pv) if route == 'smclogit' else {**thr_blocks(D.design(comp, A.FULL), pv), **rq4_blocks(comp, pv)}
            save(nm, r); print(nm, flush=True)


if __name__ == '__main__':
    t0 = time.time()
    run_cc(); print('cc done', round(time.time() - t0), flush=True)
    run_trunc(); print('trunc done', round(time.time() - t0), flush=True)
    run_cert_gologit_qr_ml(); print('main-based done', round(time.time() - t0), flush=True)
    run_imputed(); print('DONE', round(time.time() - t0), flush=True)
