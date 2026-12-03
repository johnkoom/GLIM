"""Synthetic-only shared response learner. No fitting on import."""
import math
import numpy as np
from scipy.optimize import minimize
from core import WordClock,walk,EOS

LN2=math.log(2)
LEX=.9/11172
TAILM=.9/588
RIDGE=2.

def center(theta):
    return theta-theta.mean(axis=1,keepdims=True)

def softmax(values):
    shifted=values-values.max(axis=1,keepdims=True)
    exp=np.exp(shifted)
    return exp/exp.sum(axis=1,keepdims=True)

def memory_groups(documents,model,local):
    if model.get('descriptor') is not None:return walk(documents,model['descriptor'])
    result=[]
    for document in documents:
        clock=WordClock(**local);groups=[]
        for row in document:
            valid=clock.prediction_class() is not None
            static=model.get('static')
            if not valid:groups.append(None)
            elif static=='SOURCE':groups.append(clock.events[-1])
            elif static=='CONTEXT':groups.append(clock.events[-2])
            elif static=='PAIR':groups.append(2*clock.events[-2]+clock.events[-1])
            else:groups.append(0)
            clock.observe(row['observed_code'],row['y']==EOS)
        result.append(groups)
    return result

def make_problem(documents,lv,mv,model,counts,bydoc):
    levels=4 if model.get('static')=='PAIR' else 1 if model['kind']=='GLOBAL' else 2
    N=[];P=[];X=[];baseline_bits=[]
    for d,document in enumerate(documents):
        hist=np.zeros((2,levels,19),dtype=np.int64)
        a=np.asarray(counts)-np.asarray(bydoc[d])
        for row,l,m in zip(document,lv[d],mv[d]):
            if row['c']>=0 and l is not None:
                assert m is not None
                hist[l,m,row['c']]+=1
            if row['c']>=0 and l is not None:
                p0=(a[l]+64/19)/(a[l].sum()+64)
                raw=.5*(LEX+TAILM*p0[row['c']])
            else:raw=row['fixed_probability']
            baseline_bits.append(-math.log2(raw))
        for l in range(2):
            p0=(a[l]+64/19)/(a[l].sum()+64)
            for m in range(levels):
                if not hist[l,m].sum():continue
                N.append(hist[l,m]);P.append(p0)
                if model['kind']=='GLOBAL':X.append([1.])
                elif model['kind']=='REL':X.append([1.,2*m-1.])
                else:X.append([float(k==m) for k in range(levels)])
    problem={'N':np.asarray(N,dtype=float),'P':np.asarray(P,dtype=float),'X':np.asarray(X,dtype=float),
             'baseline_bits':math.fsum(baseline_bits),'kind':model['kind']}
    problem['offset']=np.log(problem['P']) if model['kind']!='ABS' else np.full_like(problem['P'],-math.log(19))
    problem['Q0']=.5*(LEX+TAILM*problem['P'])
    return problem

def objective(flat,problem):
    X=problem['X'];theta=center(np.asarray(flat).reshape(X.shape[1],19))
    p=softmax(problem['offset']+X@theta)
    Q=.5*(LEX+TAILM*p)
    loss=-np.sum(problem['N']*np.log(Q/problem['Q0']))/LN2
    penalty=RIDGE*np.sum(theta*theta)
    weighted=problem['N']*(TAILM*p/(LEX+TAILM*p))
    dz=(p*weighted.sum(axis=1,keepdims=True)-weighted)/LN2
    gradient=center(X.T@dz+2*RIDGE*theta)
    return float(loss+penalty),gradient.ravel(),float(loss),float(penalty)

def fit(problem):
    size=problem['X'].shape[1]*19
    result=minimize(lambda z:objective(z,problem)[:2],np.zeros(size),jac=True,
                    method='L-BFGS-B',options={'maxiter':80,'maxls':20,'ftol':1e-14,'gtol':1e-7})
    theta=center(result.x.reshape(-1,19))
    value,gradient,raw,penalty=objective(theta.ravel(),problem)
    norm=float(np.max(np.abs(gradient)))
    return {'theta':theta.tolist(),'selection_score_centered':value,
            'selection_score_full':problem['baseline_bits']+value,
            'training_raw_bits':problem['baseline_bits']+raw,'penalty_bits':penalty,
            'gradient_infinity':norm,'iterations':int(result.nit),'evaluations':int(result.nfev),
            'optimizer_success':bool(result.success),'optimizer_message':str(result.message),
            'certified':norm<=1e-5 and np.isfinite(theta).all().item()}

def distribution(model,p0,m):
    if model['kind']=='NONE':return np.asarray(p0)
    theta=np.asarray(model['theta'])
    if model['kind']=='GLOBAL':values=theta[0]
    elif model['kind']=='REL':values=theta[0]+(2*m-1)*theta[1]
    else:values=theta[m]
    offset=np.log(p0) if model['kind']!='ABS' else np.full(19,-math.log(19))
    return softmax((offset+values)[None,:])[0]

def probabilities(model,documents,local,counts):
    lv=walk(documents,local);mv=memory_groups(documents,model,local)
    result=[]
    parent=[(np.asarray(hist,dtype=float)+64/19)/(sum(hist)+64) for hist in counts]
    cache={}
    for d,doc in enumerate(documents):
        values=[]
        for row,l,m in zip(doc,lv[d],mv[d]):
            if row['c']<0 or l is None or m is None:p=row['fixed_probability']
            else:
                if (l,m) not in cache:cache[l,m]=distribution(model,parent[l],m)
                p=.5*(LEX+TAILM*cache[l,m][row['c']])
            values.append(float(p))
        result.append(values)
    return result
