import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b47_fixed',ROOT/'_glim_source_query_natural_b47_20261001/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)

def frames(data,rows,words,book):
    packed=[]
    for word in words:
        value=0
        for ch in word:value=(value<<58)|int(book[ord(ch)-0xac00])
        packed.append((len(word),value))
    source={}
    for who in ('B','A'):
        ids=data[who.lower()][rows].astype(np.int64)
        for part in ('FIRST','LAST','INNER2'):
            values=[];valid=[]
            for n,word in packed:
                ok=n>=3 if part=='INNER2' else n>0;shift=58*(n-1) if part=='FIRST' and n else 58 if part=='INNER2' else 0;values.append((word>>shift)&((1<<58)-1) if ok else 0);valid.append(ok)
            source[who+'.'+part]=(np.asarray(values,dtype=np.uint64)[ids],np.asarray(valid,dtype=bool)[ids])
    return source

def phis(program,S,q,nodes,pool):
    gate=program['gate'];enabled=np.ones(len(q),dtype=bool) if gate=='ALL' else q==0 if gate=='EMPTY' else q>0;out={};role=program['role']
    if role!='ROOT':frame,valid=S[role];enabled=enabled&valid
    for j in program['queries']:
        bit=int(nodes[pool[j],6]);p=np.ones(len(q),dtype=np.int8) if role=='ROOT' else 2*((frame>>np.uint64(bit))&np.uint64(1)).astype(np.int8)-1;out[j]=p*enabled
    return out

def moments(R,P,half=None):
    G=H=0.;N=0;parts=np.zeros((2,3));members=[]
    for j,phi in P.items():
        e=R['info'][j];p=phi[e['rows']];keep=p!=0;idx=e['rows'][keep];members.append(idx);N+=len(idx);f=p[keep];b=e['b'][keep];t=e['t'][keep];G+=float(np.sum(f*(t-b)));H+=float(np.sum(f*f*b*(1-b)))
        if half is not None:
            for side in (0,1):
                k=half[idx]==side;parts[side,0]+=k.sum();parts[side,1]+=np.sum(f[k]*(t[k]-b[k]));parts[side,2]+=np.sum(f[k]*f[k]*b[k]*(1-b[k]))
    unique=np.unique(np.concatenate(members)) if members else np.empty(0,dtype=np.int64)
    if half is not None:assert abs(parts[:,1].sum()-G)<1e-8 and abs(parts[:,2].sum()-H)<1e-8 and int(parts[:,0].sum())==N
    return dict(G=G,H=H,path_terms=N,unique_symbols=len(unique),half=parts.tolist()),unique

def law(R,P,v,derivative=False):
    L=d=0.
    for j,phi in P.items():
        e=R['info'][j];p=phi[e['rows']];keep=p!=0;f=p[keep];b=e['b'][keep];t=e['t'][keep];x=f*v;L+=float(np.sum(t*x-np.log1p(b*np.expm1(x))))
        if derivative:posterior=b*np.exp(x)/(1-b+b*np.exp(x));d+=float(np.sum(f*(t-posterior)))
    return L/math.log(2),d

def ceiling(R,P):
    G=K=0.
    for j,phi in P.items():
        e=R['info'][j];p=phi[e['rows']];keep=p!=0;f=p[keep];b=e['b'][keep];t=e['t'][keep];low=b/math.e/(1-b+b/math.e);high=b*math.e/(1-b+b*math.e);G+=float(np.sum(f*(t-b)));K+=float(np.sum(np.minimum(low*(1-low),high*(1-high))))
    v=float(np.clip(G/K,-1,1)) if K else float(np.sign(G));return dict(G=G,K=K,upper_bits=(G*v-K*v*v/2)/math.log(2)+1e-6)

def oracle(R,P):
    lo=-1.;hi=1.
    if law(R,P,lo,True)[1]<=0:v=lo
    elif law(R,P,hi,True)[1]>=0:v=hi
    else:
        for _ in range(50):
            mid=(lo+hi)/2
            if law(R,P,mid,True)[1]>0:lo=mid
            else:hi=mid
        v=(lo+hi)/2
    gain,d=law(R,P,v,True);return dict(v=v,gain_bits=gain,derivative=d,tangent_upper_bits=gain+max(d*(-1-v),d*(1-v),0)/math.log(2)+1e-6)

def cost(M,N=67390):return 1+4+math.log2(M)+max(math.log2(3)+math.log2(N),.5*math.log2(N))+1
def theta(program,S,q,nodes,pool,index,v):return {pool[j]:float(phi[index]*v) for j,phi in phis(program,S,q,nodes,pool).items()}
