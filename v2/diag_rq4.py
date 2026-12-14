import numpy as np, statsmodels.api as sm, sys
sys.path.insert(0,'.'); import impute_v2 as iv
from scipy.special import expit
C=-0.6   # cut so ~ 75-80% below L2? choose so BL2 ~ 0.8
def gen(rep):
    r=np.random.default_rng(300+rep); n=3000
    x=r.normal(size=n); z=0.3*x+r.normal(size=n)
    s=0.6*x+0.6*z+0.25*x*z+r.normal(size=n)          # continuous score (PV analogue)
    bl2=(s<1.0).astype(float)                         # below Level 2 ~ 80%
    p=expit(-1.6-0.9*(s-s.mean())/s.std()); mm=r.random(n)<p   # MAR on score: low achievers more missing
    return x,z,s,bl2,mm
def logit_int(y,x,z):
    return sm.GLM(y,sm.add_constant(np.column_stack([x,z,x*z])),family=sm.families.Binomial()).fit().params[3]
def smc(x,zz,mm,r,mode,s,bl2):
    n=len(x); Xc=np.column_stack([np.ones(n),x])
    for _ in range(10):
        D=np.column_stack([np.ones(n),x,zz,x*zz])
        if mode=='lin':
            f=sm.OLS(s,D).fit(); th=r.multivariate_normal(f.params,f.cov_params()); s2=f.scale*(n-4)/r.chisquare(n-4)
        else:
            f=sm.GLM(bl2,D,family=sm.families.Binomial()).fit(); th=r.multivariate_normal(f.params,f.cov_params())
        fc=sm.OLS(zz,Xc).fit(); g=r.multivariate_normal(fc.params,fc.cov_params()); t2=fc.scale*(n-2)/r.chisquare(n-2)
        idx=np.where(mm)[0]; out=np.empty(len(idx)); todo=np.ones(len(idx),bool)
        while todo.any():
            ii=idx[todo]; zp=Xc[ii]@g+r.normal(scale=np.sqrt(t2),size=len(ii))
            mu=th[0]+th[1]*x[ii]+th[2]*zp+th[3]*x[ii]*zp
            if mode=='lin': a=np.exp(-0.5*(s[ii]-mu)**2/s2)
            else: pr=expit(mu); a=np.where(bl2[ii]==1,pr,1-pr)
            acc=r.random(len(ii))<a; w=np.where(todo)[0]; out[w[acc]]=zp[acc]; todo[w[acc]]=False
        zz[mm]=out
    return zz
truth=[]; 
# population truth of logit interaction
x,z,s,bl2,mm=gen(-299); 
r=np.random.default_rng(0); N=400000; X=r.normal(size=N); Z=0.3*X+r.normal(size=N); S=0.6*X+0.6*Z+0.25*X*Z+r.normal(size=N)
T=logit_int((S<1.0).astype(float),X,Z); print('true logit interaction',round(T,3))
B={'full':[],'cc':[],'pmm+prod(+thr)':[],'smc_lin(PV)':[],'smc_logit(BL2)':[]}
for rep in range(40):
    x,z,s,bl2,mm=gen(rep); n=len(x)
    B['full'].append(logit_int(bl2,x,z)-T); c=~mm; B['cc'].append(logit_int(bl2[c],x[c],z[c])-T)
    for meth in ['pmm+prod(+thr)','smc_lin(PV)','smc_logit(BL2)']:
        est=[]
        for m in range(5):
            r=np.random.default_rng(20000+rep*10+m); zz=z.copy(); zz[mm]=r.choice(z[~mm],mm.sum())
            if meth.startswith('pmm'):
                for _ in range(10):
                    Xd=np.column_stack([np.ones(n),x,s,x*s,bl2,x*bl2]); zz[mm]=iv.pmm_draw(Xd,zz,~mm,mm,r)
            else: zz=smc(x,zz,mm,r,'lin' if 'lin' in meth else 'logit',s,bl2)
            est.append(logit_int(bl2,x,zz))
        B[meth].append(np.mean(est)-T)
for k,v in B.items(): print(f'{k:16s} rel bias {100*np.mean(v)/T:6.1f}%  MCSE {100*np.std(v)/np.sqrt(len(v))/abs(T):.1f}%')
