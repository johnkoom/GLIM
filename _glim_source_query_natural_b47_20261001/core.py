import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b42_fixed',ROOT/'_glim_joint_forks_b42_20261001/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
NAMES=('ROOT','SOURCE_FREE2','QUERY_FREE2','CURRENT','TRUE','SHUFFLE','TOKEN','JAMO','TRUE_FREE4')

def prefix_strings(data,docs):
    import json
    records=[json.loads(x) for x in (ROOT/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()]
    values=['']*docs['prefixes'];seen=set();row=0
    for doc in records:
        token=[]
        text='\n'.join(doc['forms'])
        for offset in range(len(text)+1):
            if data['q'][row]>=0:
                assert data['q'][row]==len(token)
                prefix=''.join(token);pid=int(data['u'][row])
                if pid in seen:assert values[pid]==prefix
                else:values[pid]=prefix;seen.add(pid)
            if offset<len(text):
                if text[offset].isspace():token=[]
                else:token.append(text[offset])
            row+=1
    assert row==len(data['q']) and len(seen)==len(values)
    return values

def views(data,rows,words,prefixes,books,variant):
    key=variant if variant in books else 'TRUE';width=68 if key=='JAMO' else 58;book=books[key]
    def table(values,kind):
        bits=[];valid=[]
        for word in values:
            v=0
            for ch in word:v=(v<<width)|int(book[ord(ch)-0xac00])
            n=len(word);ok=n>=3 if kind=='INNER2' else n>0;shift=width*(n-1) if kind=='FIRST' and n else width if kind=='INNER2' else 0
            frame=((v>>shift)&((1<<width)-1)) if ok else 0
            bits.append([(frame>>i)&1 for i in range(width)]);valid.append(ok)
        return np.asarray(bits,dtype=np.uint8),np.asarray(valid,dtype=bool)
    source={};validity={};defs=[]
    for who in (('B',) if variant=='CURRENT' else ('B','A')):
        for kind in ('FIRST','LAST','INNER2'):
            bit,valid=table(words,kind);role=who+'.'+kind;ids=data[who.lower()][rows].astype(np.int64)
            source[role]=bit[ids];validity[role]=valid[ids];defs.extend((role,i) for i in range(width))
    query={}
    for kind in ('FIRST','LAST'):
        bit,_=table(prefixes,kind);query[kind]=bit[data['u'][rows].astype(np.int64)]
    return source,validity,query,defs

def registry(name,defs,width):
    if name=='ROOT':return [('ROOT',0,'NONE')]
    if name=='SOURCE_FREE2':return [(role,bit,'NONE') for role,bit in defs]
    if name=='QUERY_FREE2':return [('NONE',bit,kind) for kind in ('FIRST','LAST') for bit in range(width)]
    return [(role,bit,kind) for role,bit in defs for kind in ('FIRST','LAST')]

def groups(name,predicate,views):
    source,valid,query,_=views;role,bit,kind=predicate
    if name=='ROOT':return np.zeros(len(next(iter(source.values()))),dtype=np.uint8)
    if name=='QUERY_FREE2':return query[kind][:,bit]
    s=source[role][:,bit];good=valid[role]
    group=s.copy() if name=='SOURCE_FREE2' else 2*s+query[kind][:,bit]
    group[~good]=2 if name=='SOURCE_FREE2' else 4
    return group

def stats(R,group):
    N=np.zeros((5,len(R['info'])),dtype=np.int64);G=np.zeros_like(N,dtype=float);H=G.copy()
    for j,e in enumerate(R['info']):
        c=group[e['rows']];N[:,j]=np.bincount(c,minlength=5);G[:,j]=np.bincount(c,weights=e['residual'],minlength=5);H[:,j]=np.bincount(c,weights=e['variance'],minlength=5)
    return N,G,H

def parameters(name,N,G,H):
    if name=='ROOT':return np.ones(N.shape[1],dtype=bool),np.vstack((np.clip(G[0]/(H[0]+1),-1,1),np.zeros((4,N.shape[1]))))
    if name in ('SOURCE_FREE2','QUERY_FREE2'):
        good=(N[0]>=512)&(N[1]>=512);theta=np.zeros_like(G);theta[:2]=np.clip(G[:2]/(H[:2]+1),-1,1);return good,theta
    a=N[:4];good=(a[0]+a[1]>=512)&(a[2]+a[3]>=512)&(a[0]+a[2]>=512)&(a[1]+a[3]>=512)&(a[0]+a[3]>=512)&(a[1]+a[2]>=512)&np.all((a==0)|(a>=512),axis=0)
    theta=np.zeros_like(G)
    if name=='TRUE_FREE4':theta[:4]=np.clip(G[:4]/(H[:4]+1),-1,1)
    else:
        v=np.clip((G[0]-G[1]-G[2]+G[3])/(H[:4].sum(axis=0)+1),-1,1);theta[:4]=np.asarray([1,-1,-1,1])[:,None]*v
    return good,theta

def subsets(Q):return [(j,) for j in range(Q)]+list(itertools.combinations(range(Q),2))
def cost(name,k,M,N,Q):
    D=k*(4 if name=='TRUE_FREE4' else 2 if name.endswith('FREE2') else 1)
    output=1+math.log2(Q) if k==1 else 1+math.log2(Q-1)+math.log2(math.comb(Q,2))
    return 1+4+math.log2(M)+output+max(D*math.log2(3)+math.log2(N),D*.5*math.log2(N))+1

def scan(name,F,V,R,RV):
    defs=F[3];width=68 if name=='JAMO' else 58;predicates=registry(name,defs,width);Q=len(R['info']);pairs=subsets(Q);M=len(predicates)
    Ns=[];Gs=[];Hs=[];coefs=[];oks=[];gains=[];scores=np.full((M,len(pairs)),np.nan)
    for ci,predicate in enumerate(predicates):
        N,G,H=stats(R,groups(name,predicate,F));eligible,theta=parameters(name,N,G,H);c=groups(name,predicate,V);gain=np.full(Q,np.nan)
        for j in np.flatnonzero(eligible):
            e=RV['info'][j];v=theta[c[e['rows']],j];gain[j]=np.sum(v*e['t']-np.log1p(e['b']*np.expm1(v)))/math.log(2)
        for si,js in enumerate(pairs):
            if all(eligible[j] for j in js):scores[ci,si]=float(gain[list(js)].sum())-cost(name,len(js),M,R['n'],Q)
        Ns.append(N);Gs.append(G);Hs.append(H);coefs.append(theta);oks.append(eligible);gains.append(gain)
    finite=np.flatnonzero(np.isfinite(scores));best=None;selected=None
    if len(finite):
        flat=int(finite[np.argmax(scores.flat[finite])]);ci,si=divmod(flat,len(pairs));js=list(pairs[si]);gain=float(np.asarray(gains)[ci,js].sum());best=dict(candidate_index=ci,predicate=list(predicates[ci]),subset_index=si,queries=js,gain_bits=gain,cost_bits=cost(name,len(js),M,R['n'],Q),score_bits=float(scores[ci,si]),theta=np.asarray(coefs)[ci,:,js].T.tolist())
        if best['score_bits']>1e-9:selected=best
    arrays=dict(N=np.asarray(Ns),G=np.asarray(Gs),H=np.asarray(Hs),theta=np.asarray(coefs),eligible=np.asarray(oks),gain=np.asarray(gains),score=scores)
    return dict(candidate_count=M,predicates=[list(p) for p in predicates],eligible_single=int(np.isfinite(scores[:,:Q]).sum()),eligible_joint=int(np.isfinite(scores[:,Q:]).sum()),exact_select_rules=len(finite),best_raw=best,selected=selected),arrays
