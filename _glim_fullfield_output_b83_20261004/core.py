import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import hashlib, json, importlib.util, math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; R=H.parent; B71=R/'_glim_natural_transport_b71_20261003'; B77=R/'_glim_binding_partition_b77_20261004'
spec=importlib.util.spec_from_file_location('b71_read',B71/'core.py'); b=importlib.util.module_from_spec(spec); spec.loader.exec_module(b)
EOS=b.o.EOS; RADIX=b.o.RADIX; UNIFORM=b.o.UNIFORM; LAMBDA=4.; MASKS=[((1<<21)-1)<<37,((1<<14)-1)<<23,(1<<23)-1]
FAMILIES=('TRUE','JAMO','SHUFFLE','STATIC','SINGLE','TOKEN','HAN')
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def write(n,x):(H/n).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for item in read(H/'LOCK.json')['files']:assert sha(item['path'])==item['sha256'],item['path']
def books():
    with np.load(B71/'FEATURES.npz') as z: true=z['canonical']
    rng=np.random.default_rng(8301); shuf=true[rng.permutation(11172)]
    g=np.arange(11172,dtype=np.uint64); jamo=(g//588<<10)|(g//28%21<<5)|(g%28)
    return dict(TRUE=true,SHUFFLE=shuf,JAMO=jamo)
def masks(family):return [31<<10,31<<5,31] if family=='JAMO' else MASKS
def pattern(source,target,book,mask):
    s=np.asarray(source,dtype=int); y=np.asarray(target); han=(y>=0xac00)&(y<=0xd7a3); out=np.full(len(y),8,dtype=int)
    d=book[s[han]]^book[(y[han]-0xac00).astype(int)]; out[han]=sum(((d&m)==0).astype(int)<<i for i,m in enumerate(mask));return out
def features(family):
    out=np.zeros((9,8 if family in ('TRUE','JAMO','SHUFFLE','STATIC') else 4 if family=='SINGLE' else 2 if family=='TOKEN' else 1));out[:8,0]=1
    if out.shape[1]==8:
        for m in range(1,8):out[:8,m]=[(r&m)==m for r in range(8)]
    elif family=='SINGLE':
        for i in range(3):out[:8,1+i]=[(r>>i)&1 for r in range(8)]
    elif family=='TOKEN':out[7,1]=1
    return out
def parents():
    z=np.load(B71/'PARENTS.npz'); result=[]
    for i in (0,1):
        tables={}
        for layer in ('U','c1','c2','u','RECENT'):
            t=object.__new__(b.o.Table)
            for name in ('address','total','key','count'):setattr(t,name,z[f'parent{i}_{layer}_{name}'])
            tables[layer]=t
        result.append(tables)
    z.close();return result
def compile_tables(tables,book,mask):
    labels=[];multiplicity=[]
    for subset in range(8):
        merged=sum(mask[i] for i in range(3) if (subset>>i)&1)
        _,inv=np.unique(book&np.uint64(merged),return_inverse=True); labels.append(inv.astype(np.uint64));multiplicity.append(np.bincount(inv))
    compiled={}
    for name,t in tables.items():
        y=t.key%RADIX; han=(y>=0xac00)&(y<=0xd7a3); row=t.key[han]//RADIX; glyph=(y[han]-0xac00).astype(int); columns=[]
        for lab in labels:
            keys=row*16384+lab[glyph]; unique,inv=np.unique(keys,return_inverse=True)
            counts=np.bincount(inv,weights=t.count[han]).astype(np.uint64);columns.append((unique,counts))
        compiled[name]=columns
    return labels,multiplicity,compiled
def intersection(data,rows,sources,tables,compiled):
    labels,multiplicity,columns=compiled; out=np.column_stack([multiplicity[m][labels[m][sources].astype(int)]*UNIFORM for m in range(8)])
    active=data['q'][rows]>=0
    for name,alpha in [('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]:
        t=tables[name]; address=np.zeros(len(rows),np.uint64) if name=='U' else b.o.addresses(data,name)[rows]
        ix=np.searchsorted(t.address,address); safe=np.minimum(ix,len(t.address)-1);valid=(ix<len(t.address))&(t.address[safe]==address)
        n=t.total[safe]*valid; counts=np.zeros_like(out)
        for m,(keys,values) in enumerate(columns[name]):
            q=safe.astype(np.uint64)*16384+labels[m][sources]; pos=np.searchsorted(keys,q)
            if len(keys):
                at=np.minimum(pos,len(keys)-1); ok=(pos<len(keys))&(keys[at]==q)&valid;counts[:,m]=values[at]*ok
        changed=(counts+alpha*out)/(n[:,None]+alpha)
        if name in ('u','RECENT'):out[active]=changed[active]
        else:out=changed
    return out
def disjoint(inter):
    out=np.zeros((len(inter),9))
    for r in range(8):
        for t in range(8):
            if (t&r)==r:out[:,r]+=(-1)**((t^r).bit_count())*inter[:,t]
    out[:,8]=1-inter[:,0]; worst=float(out.min());assert worst>=-2e-12,worst
    out=np.maximum(out,0);assert np.max(np.abs(out.sum(axis=1)-1))<2e-12
    return out/out.sum(axis=1)[:,None],worst
def make_route(records,docs,y,basep):
    models=read(B77/'MODEL.json');model=next(m for m in models if m['kind']=='COUNT_ROUTE');lookup={tuple(k):np.asarray(w) for k,w in zip(model['keys'],model['weights'])}; boundary={int(k):v for k,v in read(B77/'BOUNDARY.json').items()}
    N=len(y); beta=np.zeros(N);target=np.full((N,8),-1,dtype=np.int64);mass=np.zeros((N,8));p=np.zeros(N);chunk=np.empty(N,dtype=int);offset=0
    for ci,r in enumerate(records):
        prior=lookup.get(tuple(r['countkey']),np.asarray(model['global']));sources=r['sources'];valid=len(sources); bw=prior[0]+prior[1+valid:].sum();logbase=0.; live=np.ones(valid,dtype=bool)
        for j in range(len(r['w'])+1):
            at=offset+j;assert int(docs[at])==r['doc'];expect=ord(r['w'][j]) if j<len(r['w']) else r['d'];assert int(y[at])==expect
            logs=np.r_[math.log(bw)+logbase,[math.log(prior[k+1]) if live[k] else -np.inf for k in range(valid)]]; mx=logs.max();post=np.exp(logs-mx);post/=post.sum();beta[at]=post[0];p[at]=beta[at]*basep[at];chunk[at]=ci
            for k,w in enumerate(sources):
                if not live[k]:continue
                if j<len(w):
                    t=ord(w[j]);target[at,k]=t;mass[at,k]=post[k+1];p[at]+=post[k+1]*(t==expect)
                elif j==len(w):p[at]+=post[k+1]*boundary.get(expect,0.)
                else:raise AssertionError('Live copy beyond boundary')
            logbase+=math.log(basep[at])
            for k,w in enumerate(sources):live[k]=live[k] and j<len(w) and ord(w[j])==expect
        offset+=len(r['w'])+1
    assert offset==N and np.all(p>0) and np.all(p<=1+1e-12)
    return dict(beta=beta,target=target,mass=mass,p=p,chunk=chunk)
def route_groups(basegroups,route,sources,book,mask):
    out=route['beta'][:,None]*basegroups
    for k in range(8):
        good=route['target'][:,k]>=0; pos=np.flatnonzero(good); cat=pattern(sources[good],route['target'][good,k],book,mask);np.add.at(out,(pos,cat),route['mass'][good,k])
    out[:,8]+=1-route['beta']-route['mass'].sum(axis=1)
    assert out.min()>-2e-12 and np.max(np.abs(out.sum(axis=1)-1))<2e-12
    out=np.maximum(out,0);return out/out.sum(axis=1)[:,None]
def objective(w,mass,label,phi):
    logits=phi@w; peak=float(logits.max()); e=np.exp(logits-peak);normal=mass@e;prob=mass*e[None,:]/normal[:,None]
    mean=prob@phi; grad=phi[label].sum(axis=0)-mean.sum(axis=0)-LAMBDA*w
    hessian=phi.T@(prob.sum(axis=0)[:,None]*phi)-mean.T@mean+LAMBDA*np.eye(len(w))
    value=float((phi[label]@w-np.log(normal)-peak).sum()-LAMBDA*.5*(w@w))
    return value,grad,hessian
def fit(mass,label,phi):
    w=np.zeros(phi.shape[1]);trace=[]
    for step in range(61):
        value,g,h=objective(w,mass,label,phi);gap=float(g@g/(2*LAMBDA));trace.append(dict(step=step,objective=value,gap_nats=gap))
        if gap<=1e-8:return dict(weights=w.tolist(),gap_nats=gap,updates=step,objective=value,trace=trace)
        assert step<60,'Uncertified optimizer';direction=np.linalg.solve(h,g);scale=1.
        while scale>=2**-30:
            proposal=w+scale*direction;nv=objective(proposal,mass,label,phi)[0]
            if nv>=value+1e-4*scale*float(g@direction)-1e-10:break
            scale*=.5
        assert scale>=2**-30;w=proposal
    raise AssertionError('Uncertified')
def loggain(model,mass,label,phi):
    w=np.asarray(model['weights']);logits=phi@w;peak=logits.max();return phi[label]@w-np.log(mass@np.exp(logits-peak))-peak
def dataset():
    data,words,meta=b.o.dataset();return data,words
def prepare_groups(data,rows,sources,parents,compiled,parent_docs,train):
    inter=np.empty((len(rows),8))
    if train:
        for i in (0,1):
            take=np.isin(data['doc'][rows],parent_docs[i]);inter[take]=intersection(data,rows[take],sources[take],parents[1-i],compiled[1-i])
    else:inter=(intersection(data,rows,sources,parents[0],compiled[0])+intersection(data,rows,sources,parents[1],compiled[1]))/2
    return disjoint(inter)
