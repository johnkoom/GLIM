"""Parent-free conditional role fitting and matched joint intercept control."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[n]='1'
import hashlib,importlib.util,json,math
from itertools import product
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(n,x):
    p=H/n;assert not p.exists(),p
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
sp=importlib.util.spec_from_file_location('legal_b140',ROOT/'_glim_joint_role_read_b140_20261008'/'core.py')
legacy=importlib.util.module_from_spec(sp);sp.loader.exec_module(legacy)
key=legacy.key;EOS=legacy.EOS
class Legal(legacy.Predictor):
    def __init__(self,m):
        self.m=m;self.S=m['literal_words'];self.eta=.25
        self.GS=[math.exp(self.logG(w)) for w in self.S];self.K=.75+.25*sum(self.GS)
PARTS=[(0,)+v for v in product((0,1),repeat=3)]
def sigmoid(v):return 1/(1+np.exp(-v))
def group_counts(tab,u):
    return [[sum(tab[s][a][y] for a in range(4) if u[a]==x) for x,y in [(0,0),(0,1),(1,0),(1,1)]] for s in range(4)]
def series(row):
    k0,f0,k1,f1=row;n0=k0+f0;n1=k1+f1;k=k0+k1
    t=np.arange(max(0,k-n0),min(n1,k)+1,dtype=float)
    logC=lambda n,k:math.lgamma(n+1)-math.lgamma(k+1)-math.lgamma(n-k+1)
    logs=np.array([logC(n1,int(x))+logC(n0,k-int(x)) for x in t])
    return t,logs,k1
def conditional_eval(v,seq):
    value=.5*v*v;grad=v;hess=1.;ll=0.
    for t,l,k1 in seq:
        a=l+v*t;mx=float(max(a));w=np.exp(a-mx);w/=w.sum()
        z=mx+math.log(float(np.exp(a-mx).sum()));mean=float(w@t);variance=float(w@((t-mean)**2))
        ll+=v*k1-z;grad+=mean-k1;hess+=variance
    return value-ll,grad,hess,ll
def scalar_fit(fun):
    v=0.;iterations=0
    for iterations in range(40):
        val,g,h,ll=fun(v)
        if abs(g)<1e-8:break
        d=g/h
        for half in range(20):
            step=2.**(-half);new=v-step*d
            if fun(new)[0]<=val-1e-4*step*g*d+1e-12:v=new;break
        else:raise AssertionError('Scalar line search')
    val,g,h,ll=fun(v);assert abs(g)<=1e-6 and h>=1-1e-10
    return {'coefficient':v,'objective':val,'loglik':ll,'gradient':g,'hessian':h,'iterations':iterations}
def conditional(tab,z,u,G):
    rows=group_counts(tab,u);seq=[series(r) for r in rows]
    fitted=[scalar_fit(lambda v,subset=[seq[s] for s in range(4) if z[s]==g]:conditional_eval(v,subset)) for g in range(G)]
    return {'z':list(z),'u':list(u),'delta':[r['coefficient'] for r in fitted],'scalar_fits':fitted,
            'objective':sum(r['objective'] for r in fitted)}
def calibrate(tab,m):
    fits=[]
    for s,row in enumerate(group_counts(tab,m['u'])):
        k0,f0,k1,f1=row;n=np.array([k0+f0,k1+f1],float);k=k0+k1
        x=np.array([-.5,.5])*m['delta'][m['z'][s]]
        def fn(a):
            t=a+x;p=sigmoid(t);ll=k*a+k0*x[0]+k1*x[1]-float(n@np.logaddexp(0,t))
            return -ll+.5*a*a,float(n@p-k+a),float(n@(p*(1-p))+1),ll
        fits.append(scalar_fit(fn))
    m=dict(m,alpha=[f['coefficient'] for f in fits],alpha_fits=fits);return m
def best(rows):return min(rows,key=lambda r:(round(r['objective'],9),r['z'],r['u']))
def design(kind,s,a,z,u):
    if kind=='PROFILE':
        X=np.zeros((len(s),6));X[np.arange(len(s)),s]=1;X[np.arange(len(s)),4+np.array(z)[s]]=np.array(u)[a]-.5
    elif kind=='ABSOLUTE':X=np.eye(4)[2*np.array(z)[s]+np.array(u)[a]]
    else:
        assert kind=='ADDITIVE';X=np.zeros((len(s),7));X[np.arange(len(s)),s]=1
        for i,ctx in enumerate(a):
            if ctx:X[i,3+ctx]=1
    return X
def full_fit(tab,kind,z,u):
    s=np.repeat(np.arange(4),4);a=np.tile(np.arange(4),4);ar=np.asarray(tab,float).reshape(16,2)
    n=ar.sum(axis=1);k=ar[:,0];X=design(kind,s,a,z,u)
    def fun(v):
        t=X@v;p=sigmoid(t);ll=float(k@t-n@np.logaddexp(0,t))
        return -ll+.5*float(v@v),X.T@(n*p-k)+v,X.T@((n*p*(1-p))[:,None]*X)+np.eye(len(v)),ll
    v=np.zeros(X.shape[1])
    for it in range(40):
        val,g,h,ll=fun(v)
        if max(abs(g))<1e-8:break
        d=np.linalg.solve(h,g)
        for half in range(20):
            step=2.**(-half);new=v-step*d
            if fun(new)[0]<=val-1e-4*step*float(g@d)+1e-12:v=new;break
        else:raise AssertionError('Joint line search')
    val,g,h,ll=fun(v);assert max(abs(g))<=1e-6
    return {'kind':kind,'z':list(z),'u':list(u),'coefficients':v.tolist(),'objective':val,'gradient_max':float(max(abs(g))),
            'hessian_min_eigenvalue':float(np.linalg.eigvalsh(h)[0]),'iterations':it,'loglik':ll}
def parsed(text):
    out=[];w=''
    for x in text:
        if x.isspace():out.append((w,ord(x)));w=''
        else:w+=x
    return out+[(w,EOS)]
