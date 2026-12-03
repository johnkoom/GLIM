import os
for n in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[n]='1'
import json,hashlib,math,importlib.util
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;B77=R/'_glim_binding_partition_b77_20261004';EOS=0x110000;K=4
s=importlib.util.spec_from_file_location('canonical_encoder',R/'glim_encoder.py');enc=importlib.util.module_from_spec(s);s.loader.exec_module(enc)
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for e in read(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256'],e['path']
def program(word):return tuple((1,int(enc.encode_syllable(c),2)) if '가'<=c<='힣' else (0,ord(c)) for c in word)
def pack(word):return b''.join(bytes([t])+int(v).to_bytes(8,'little') for t,v in program(word))
def args(r):return (r['sources'][1],r['sources'][0]) if len(r['sources'])>=2 else ('','')
def hidden(r):
    a,b=args(r)
    return bool(a and b) and int.from_bytes(hashlib.sha256(len(a).to_bytes(4,'little')+pack(a)+len(b).to_bytes(4,'little')+pack(b)).digest()[:8],'little')%5==0
def vocabulary(records,limit=128):
    count=Counter(r['w'] for r in records);return sorted((w for w,n in count.items() if n>=2),key=lambda w:(-count[w],w))[:limit]
def base(records):
    char=Counter(c for r in records for c in r['w']);N=sum(char.values());C=len(records);st=C/(N+C);boundary=Counter(str(r['d']) for r in records);universe=[i for i in range(EOS) if not 0xd800<=i<=0xdfff and chr(i).isspace()]+[EOS]
    return dict(chars={str(ord(c)):n for c,n in char.items()},char_total=N,chunks=C,stop=st,nonboundary_alphabet=EOS-2048-len(universe)+1,boundary={str(d):(boundary[str(d)]+1)/(C+len(universe)) for d in universe})
def cache(records,bas,vocab):
    lookup={program(w):i+1 for i,w in enumerate(vocab)};keys=[];lp=[];lb=[];ch=bas['chars'];U=bas['nonboundary_alphabet'];stop=bas['stop']
    for r in records:
        d=bas['boundary'][str(r['d'])];logb=math.log(d);logp=math.log(stop)+logb
        for c in r['w']:logp+=math.log(1-stop)+math.log((ch.get(str(ord(c)),0)+1/U)/(bas['char_total']+1))
        keys.append(lookup.get(program(r['w']),0));lp.append(logp);lb.append(logb)
    return dict(cat=np.asarray(keys,int),lp0=np.asarray(lp),lb=np.asarray(lb))
def subset(ca,take):return {n:v[take] for n,v in ca.items()}
def likelihood(weights,groups,ca):
    w=weights[groups];lp=ca['lp0']+np.log(w[:,0]);known=ca['cat']>0;at=np.flatnonzero(known);lp[known]=np.logaddexp(lp[known],ca['lb'][known]+np.log(w[at,ca['cat'][known]]));return lp
def fit_weights(groups,ca,G,prior,alpha,maxiter=200):
    D=len(prior);w=np.tile(prior,(G,1));ng=np.bincount(groups,minlength=G);trace=[];known=ca['cat']>0;at=np.flatnonzero(known)
    for iteration in range(maxiter+1):
        ll=likelihood(w,groups,ca);resp=np.ones(len(groups));resp[known]=np.exp(ca['lp0'][known]+np.log(w[groups[known],0])-ll[known]);counts=np.zeros((G,D));counts[:,0]=np.bincount(groups,weights=resp,minlength=G)
        if len(at):counts+=np.bincount(groups[known]*D+ca['cat'][known],weights=1-resp[known],minlength=G*D).reshape(G,D)
        grad=(counts+alpha*prior[None,:])/w;gap=float(np.maximum(0,grad.max(axis=1)-(ng+alpha)).sum());obj=float(ll.sum()+alpha*np.sum(prior[None,:]*np.log(w)));trace.append(dict(iteration=iteration,objective=obj,tangent_gap_nats=gap))
        if gap<=.01:return w,dict(updates=iteration,gap_nats=gap,trace=trace,groups=G,alpha=alpha)
        assert iteration<maxiter,'pi not certified';new=(counts+alpha*prior)/(ng[:,None]+alpha);assert np.max(np.abs(new.sum(axis=1)-1))<1e-12;w=new
    raise AssertionError('pi not certified')
def eligibility(records):
    bs=defaultdict(set);aa=defaultdict(set)
    for r in records:
        a,b=args(r)
        if a and b:bs[b].add(a);aa[a].add(b)
    return sorted(b for b,x in bs.items() if len(x)>=2),sorted(a for a,x in aa.items() if len(x)>=2)
def indices(records,source,context):
    sb={program(w):i for i,w in enumerate(source)};aa={program(w):i for i,w in enumerate(context)};b=[];a=[]
    for r in records:
        x,y=args(r);b.append(sb.get(program(y),-1));a.append(aa.get(program(x),-1))
    return np.asarray(b,int),np.asarray(a,int)
def memberships(records,source,context,ca):
    bi,ai=indices(records,source,context);good=(bi>=0)&(ai>=0);freq=np.bincount(ai[good],minlength=len(context));order=sorted(range(len(context)),key=lambda i:(-int(freq[i]),context[i]));c=np.empty(len(context),int)
    for rank,j in enumerate(order):c[j]=rank%K
    anchor=order[0];z=[]
    for i in range(len(source)):
        take=(bi==i)&good&(ai==anchor)
        if not take.any():take=(bi==i)&good
        counts=np.bincount(ca['cat'][take],minlength=int(ca['cat'].max())+1);z.append(int(counts.argmax())%K)
    return np.asarray(z,int),c,bi,ai,good
def group_for(bi,ai,z,c):
    valid=(bi>=0)&(ai>=0);g=np.zeros(len(bi),int);g[valid]=z[bi[valid]]*K+c[ai[valid]];return g,valid
def alternating(records,ca,globalw,source,context):
    z,c,bi,ai,good=memberships(records,source,context,ca);assert good.any();ix=np.flatnonzero(good);cc=subset(ca,ix);tr=[];w=None;last=-np.inf
    for epoch in range(6):
        g=z[bi[good]]*K+c[ai[good]];w,cert=fit_weights(g,cc,K*K,globalw,64)
        assert cert['trace'][-1]['objective']>=last-1e-7;last=cert['trace'][-1]['objective'];tr.append(dict(epoch=epoch,phase='pi',certificate=cert))
        scores=np.zeros((len(source),K))
        for v in range(K):np.add.at(scores[:,v],bi[good],likelihood(w,v*K+c[ai[good]],cc))
        best=scores.argmax(axis=1);best=np.where(np.abs(scores[np.arange(len(source)),z]-scores[np.arange(len(source)),best])<1e-10,z,best);changed_b=int(np.sum(best!=z));z=best
        scores=np.zeros((len(context),K))
        for v in range(K):np.add.at(scores[:,v],ai[good],likelihood(w,z[bi[good]]*K+v,cc))
        best=scores.argmax(axis=1);best=np.where(np.abs(scores[np.arange(len(context)),c]-scores[np.arange(len(context)),best])<1e-10,c,best);changed_a=int(np.sum(best!=c));c=best
        tr.append(dict(epoch=epoch,phase='memberships',changed_source=changed_b,changed_context=changed_a))
    w,cert=fit_weights(z[bi[good]]*K+c[ai[good]],cc,K*K,globalw,64);tr.append(dict(epoch=6,phase='final_pi',certificate=cert));assert cert['trace'][-1]['objective']>=last-1e-7
    return z,c,w,tr
def fitting(records):
    vocab=vocabulary(records);bas=base(records);ca=cache(records,bas,vocab);D=len(vocab)+1;counts=np.bincount(ca['cat'],minlength=D)[1:]+1;prior=np.r_[.5,.5*counts/counts.sum()];globalw,cert=fit_weights(np.zeros(len(records),int),ca,1,prior,1);globalw=globalw[0];source,context=eligibility(records);z,c,joint,trace=alternating(records,ca,globalw,source,context);bi,ai=indices(records,source,context);valid=(bi>=0)&(ai>=0)
    # Strong word-specific marginal controls include words lacking class eligibility.
    sb=sorted({args(r)[1] for r in records if args(r)[1]});aa=sorted({args(r)[0] for r in records if args(r)[0]});bx,ax=indices(records,sb,aa);models={};certs={'GLOBAL':cert}
    for name,ids,n in [('SOURCE_EXACT',bx,len(sb)),('CONTEXT_EXACT',ax,len(aa))]:
        take=ids>=0;ww,co=fit_weights(ids[take],subset(ca,take),n,globalw,64);models[name]=ww.tolist();certs[name]=co
    rng=np.random.default_rng(8501);rz=rng.integers(0,K,len(source));rc=rng.integers(0,K,len(context));rw,co=fit_weights(rz[bi[valid]]*K+rc[ai[valid]],subset(ca,valid),K*K,globalw,64);certs['RANDOM_JOINT']=co
    sw,co=fit_weights(z[bi[valid]],subset(ca,valid),K,globalw,64);certs['SOURCE_CLASS']=co;cw,co=fit_weights(c[ai[valid]],subset(ca,valid),K,globalw,64);certs['CONTEXT_CLASS']=co
    return dict(vocab=vocab,base=bas,global_weights=globalw.tolist(),source=source,context=context,source_programs=[program(w) for w in source],context_programs=[program(w) for w in context],z=z.tolist(),c=c.tolist(),joint=joint.tolist(),random_z=rz.tolist(),random_c=rc.tolist(),random_joint=rw.tolist(),source_class=sw.tolist(),context_class=cw.tolist(),source_exact_words=sb,context_exact_words=aa,models=models,certificates=certs,class_trace=trace,FIT_events=len(records))
NAMES=('JOINT_LEARNED','GLOBAL','SOURCE_EXACT','CONTEXT_EXACT','ADDITIVE_EXACT','RANDOM_JOINT','ADDITIVE_LEARNED')
def predict(model,records):
    ca=cache(records,model['base'],model['vocab']);globalw=np.asarray(model['global_weights']);glob=likelihood(globalw[None,:],np.zeros(len(records),int),ca);out={'GLOBAL':glob};bi,ai=indices(records,model['source'],model['context']);z=np.asarray(model['z']);c=np.asarray(model['c']);g,valid=group_for(bi,ai,z,c)
    for name,weights,zz,cc in [('JOINT_LEARNED',model['joint'],z,c),('RANDOM_JOINT',model['random_joint'],np.asarray(model['random_z']),np.asarray(model['random_c']))]:
        ids,good=group_for(bi,ai,zz,cc);p=glob.copy();p[good]=likelihood(np.asarray(weights),ids[good],subset(ca,good));out[name]=p
    bx,ax=indices(records,model['source_exact_words'],model['context_exact_words'])
    for name,ids in [('SOURCE_EXACT',bx),('CONTEXT_EXACT',ax)]:
        good=ids>=0;p=glob.copy();p[good]=likelihood(np.asarray(model['models'][name]),ids[good],subset(ca,good));out[name]=p
    out['ADDITIVE_EXACT']=np.logaddexp(out['SOURCE_EXACT'],out['CONTEXT_EXACT'])-math.log(2);p=glob.copy();p[valid]=np.logaddexp(likelihood(np.asarray(model['source_class']),z[bi[valid]],subset(ca,valid)),likelihood(np.asarray(model['context_class']),c[ai[valid]],subset(ca,valid)))-math.log(2);out['ADDITIVE_LEARNED']=p
    assert all(np.all(np.isfinite(v)) and np.all(v<=1e-12) for v in out.values());return out,valid
