import numpy as np, statsmodels.api as sm, sys
sys.path.insert(0,'.'); import impute_v2 as iv
from scipy.stats import norm
def gen(rep):
    r=np.random.default_rng(900+rep); n=2000
    x=r.normal(size=n); z=0.3*x+r.normal(size=n)
    y=0.5*x+0.5*z+0.4*x*z+r.normal(size=n)
    p=1/(1+np.exp(-(-1.2-0.8*(y-y.mean())/y.std()))); mm=r.random(n)<p
    return x,z,y,mm
def normdraw(X,yv,obs,mis,r):
    Xo,yo=X[obs],yv[obs]; V=np.linalg.inv(Xo.T@Xo); b=V@Xo.T@yo; res=yo-Xo@b
    s2=res@res/r.chisquare(obs.sum()-X.shape[1]); bd=b+np.linalg.cholesky(V*s2)@r.standard_normal(X.shape[1])
    return X[mis]@bd+r.normal(scale=np.sqrt(s2),size=mis.sum())
def smc(x,zz,y,mm,r):
    # SMC-FCS (Bartlett et al. 2015) for linear substantive model y ~ x + z + xz, normal covariate model z|x
    n=len(x)
    for _ in range(10):
        # 1) substantive model draw (approx: fit on current data, draw from normal approx)
        D=np.column_stack([np.ones(n),x,zz,x*zz]); fit=sm.OLS(y,D).fit()
        th=r.multivariate_normal(fit.params,fit.cov_params()); s2=fit.scale*(n-4)/r.chisquare(n-4)
        # 2) covariate model z|x draw
        Xc=np.column_stack([np.ones(n),x]); fc=sm.OLS(zz,Xc).fit()
        g=r.multivariate_normal(fc.params,fc.cov_params()); t2=fc.scale*(n-2)/r.chisquare(n-2)
        # 3) rejection sampling for missing z
        idx=np.where(mm)[0]; out=np.empty(len(idx)); todo=np.ones(len(idx),bool)
        while todo.any():
            ii=idx[todo]; zp=Xc[ii]@g+r.normal(scale=np.sqrt(t2),size=len(ii))
            mu=th[0]+th[1]*x[ii]+th[2]*zp+th[3]*x[ii]*zp
            acc=r.random(len(ii))< np.exp(-0.5*(y[ii]-mu)**2/s2)
            w=np.where(todo)[0]; out[w[acc]]=zp[acc]; todo[w[acc]]=False
        zz[mm]=out
    return zz
B={'pmm+prod':[],'norm+prod':[],'smcfcs':[],'full':[]}
for rep in range(40):
    x,z,y,mm=gen(rep); n=len(x)
    B['full'].append(sm.OLS(y,sm.add_constant(np.column_stack([x,z,x*z]))).fit().params[3]-0.4)
    for meth in ['pmm+prod','norm+prod','smcfcs']:
        est=[]
        for m in range(5):
            r=np.random.default_rng(10000+rep*10+m); zz=z.copy(); zz[mm]=r.choice(z[~mm],mm.sum())
            if meth=='smcfcs': zz=smc(x,zz,y,mm,r)
            else:
                for _ in range(10):
                    X=np.column_stack([np.ones(n),x,y,x*y])
                    zz[mm]= iv.pmm_draw(X,zz,~mm,mm,r) if meth=='pmm+prod' else normdraw(X,zz,~mm,mm,r)
            est.append(sm.OLS(y,sm.add_constant(np.column_stack([x,zz,x*zz]))).fit().params[3])
        B[meth].append(np.mean(est)-0.4)
for k,v in B.items(): print(k,'rel bias %.1f%%  (MCSE %.1f%%)'%(100*np.mean(v)/0.4,100*np.std(v)/np.sqrt(len(v))/0.4))
