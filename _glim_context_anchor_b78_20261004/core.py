import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,json,math,sys
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_binding_partition_b77_20261004'
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
N=67;QSIZE=N*9;ASTART=QSIZE;JSTART=QSIZE+N;SIZE=JSTART+N*N
KINDS=['QUERY_ONLY','ANCHOR_ONLY','ADDITIVE','UNBOUND','BOUND','SHUFFLE_BIND']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(n,v):(H/n).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf8')
def han(w):return bool(w) and all('가'<=c<='힣' for c in w)
def lexicon(records):
    counts=Counter(r['w'] for r in records if han(r['w']))
    words=sorted(counts,key=lambda w:(-counts[w],w))[:64]
    assert len(words)==64
    return words,counts
def wordcode(w):return tuple(int(encode_syllable(c),2) for c in w)
def anchored(records):
    out=[];history=[];lastdoc=None;query=None
    for r in records:
        if r['doc']!=lastdoc:history=[];query=None;lastdoc=r['doc']
        sources=history[-8:][::-1]
        assert [x['word'] for x in sources]==r['sources']
        anchors=[x['anchor'] for x in sources]
        out.append(dict(doc=r['doc'],pos=r['pos'],query=query,anchors=anchors,source_words=r['sources']))
        # The just-observed chunk may now complete an earlier source's anchor.
        if history and not history[-1]['filled']:
            history[-1]['anchor']=r['w'];history[-1]['filled']=True
        query=r['w']
        if han(r['w']):
            history.append(dict(word=r['w'],code=wordcode(r['w']),anchor=None,filled=False))
            history=history[-8:]
    return out
def descriptors(records,anchors,lex):
    native={wordcode(w):j+1 for j,w in enumerate(lex)}
    def code(w):
        if w is None:return 66
        if w=='':return 65
        return native.get(wordcode(w),0) if han(w) else 0
    q=np.asarray([code(r['query']) for r in anchors],dtype=np.int32);a=np.zeros((len(records),8),dtype=np.int32)
    valid=np.asarray([r['valid'] for r in records],dtype=bool)
    for i,row in enumerate(anchors):
        for j,word in enumerate(row['anchors']):a[i,j]=code(word)
    return q,a,valid
def permute(a,valid):
    b=a.copy()
    for i,k in enumerate(valid.sum(axis=1)):b[i,:k]=a[i,:k][::-1]
    return b
def mode(kind):return 'BOUND' if kind=='SHUFFLE_BIND' else kind
def logits(beta,q,a,valid,kind):
    kind=mode(kind);z=np.zeros((len(q),9));n=valid.sum(axis=1);den=np.maximum(n,1)
    if kind!='ANCHOR_ONLY':z+=beta[:QSIZE].reshape(N,9)[q]
    if kind!='QUERY_ONLY':
        extra=beta[ASTART:JSTART][a]
        if kind in ('BOUND','UNBOUND'):extra=extra+beta[JSTART:].reshape(N,N)[q[:,None],a]
        extra=extra*valid
        if kind=='UNBOUND':z[:,1:]+=((extra.sum(axis=1)/den)[:,None])*valid
        else:z[:,1:]+=extra
    return z
def distributions(beta,q,a,valid,kind,prior,L):
    z=logits(beta,q,a,valid,kind)+np.log(prior);z-=z.max(axis=1,keepdims=True);exp=np.exp(z);theta=exp/exp.sum(axis=1,keepdims=True)
    logs=L+np.log(theta);top=logs.max(axis=1);x=np.exp(logs-top[:,None]);total=x.sum(axis=1);post=x/total[:,None]
    return theta,post,top+np.log(total)
def grad_hess(delta,theta,q,a,valid,kind):
    kind=mode(kind);g=np.zeros(SIZE);h=np.zeros(SIZE);fisher=theta*(1-theta);qid=q[:,None]*9+np.arange(9)
    if kind!='ANCHOR_ONLY':
        g[:QSIZE]=np.bincount(qid.ravel(),weights=delta.ravel(),minlength=QSIZE)
        h[:QSIZE]=np.bincount(qid.ravel(),weights=fisher.ravel(),minlength=QSIZE)
    if kind!='QUERY_ONLY':
        if kind=='UNBOUND':
            den=np.maximum(valid.sum(axis=1),1);d=(delta[:,1:]*valid).sum(axis=1)/den;f=(fisher[:,1:]*valid).sum(axis=1)/den
            v=np.broadcast_to(d[:,None],a.shape)[valid];v2=np.broadcast_to(f[:,None],a.shape)[valid]
        else:v=delta[:,1:][valid];v2=fisher[:,1:][valid]
        g[ASTART:JSTART]=np.bincount(a[valid],weights=v,minlength=N);h[ASTART:JSTART]=np.bincount(a[valid],weights=v2,minlength=N)
        if kind in ('BOUND','UNBOUND'):
            pair=np.broadcast_to(q[:,None],a.shape)*N+a
            g[JSTART:]=np.bincount(pair[valid],weights=v,minlength=N*N);h[JSTART:]=np.bincount(pair[valid],weights=v2,minlength=N*N)
    return g,h
def fit(q,a,valid,kind,prior,L):
    if kind=='SHUFFLE_BIND':a=permute(a,valid)
    beta=np.zeros(SIZE);trace=[]
    for iteration in range(40):
        theta,post,ll=distributions(beta,q,a,valid,kind,prior,L);objective=float(ll.sum()-2*np.dot(beta,beta));g,h=grad_hess(post-theta,theta,q,a,valid,kind);gradient=g-4*beta
        step=np.clip(gradient/(h+4),-.5,.5);accepted=False
        for j in range(8):
            trial=beta+step*(.5**j)
            interaction=trial[JSTART:].reshape(N,N)
            interaction-=interaction.mean(axis=1,keepdims=True)+interaction.mean(axis=0,keepdims=True)-interaction.mean()
            _,_,new=distributions(trial,q,a,valid,kind,prior,L);new_objective=float(new.sum()-2*np.dot(trial,trial))
            if new_objective>=objective-1e-9:beta=trial;accepted=True;break
        trace.append(dict(iteration=iteration,objective=objective,new_objective=new_objective if accepted else objective,accepted=accepted,step_scale=.5**j if accepted else 0))
    return beta,trace
def effective(theta,valid):
    copy=theta[:,1:]*valid;return theta[:,0]+(theta[:,1:]*(~valid)).sum(axis=1),copy
def diagnostic_theta(total_source,within_source,valid):
    base,x=effective(total_source,valid);_,y=effective(within_source,valid);mass=x.sum(axis=1);ymass=y.sum(axis=1)
    mix=np.zeros_like(total_source);mix[:,0]=base;mix[:,1:]=np.divide(y,ymass[:,None],out=np.zeros_like(y),where=ymass[:,None]>0)*mass[:,None]
    assert np.allclose(mix.sum(axis=1),1)
    return mix
def logmixture(theta,L):
    with np.errstate(divide='ignore'):z=L+np.log(theta)
    maximum=z.max(axis=1);return maximum+np.log(np.exp(z-maximum[:,None]).sum(axis=1))
