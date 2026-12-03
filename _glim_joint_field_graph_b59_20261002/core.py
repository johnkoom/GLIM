import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b58_fixed',R/'_glim_prequential_field_credit_b58_20261002/core.py');prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev);o=prev.o;c=prev.c
PARENTS=prev.PARENTS

def shortlist(old):
    pools=[];cases=[]
    for parent in PARENTS:
        for kind in ('ROOT','TRUE'):
            for field in range(3):
                es=[e for e in old['entries'] if e['protocol']=='PRE' and e['parent']==parent and e['kind']==kind and e['program']['field']==field];top=sorted(es,key=lambda e:(-e['fit_objective_nats'],e['index']))[:4];assert len(top)==4;pools.append(dict(parent=parent,kind=kind,field=field,indices=[e['index'] for e in top],fit_scores=[e['fit_objective_nats'] for e in top]))
                for aa,bb in itertools.combinations(sorted(top,key=lambda e:e['index']),2):cases.append(dict(parent=parent,kind=kind,field=field,indices=[aa['index'],bb['index']],edges=[(aa['program']['a'],aa['program']['b']),(bb['program']['a'],bb['program']['b'])],naive_v=[aa['v'],bb['v']]))
    assert len(cases)==108;return pools,cases

def graph(edges):
    assert len(edges)==len(set(edges));nodes=sorted(set(itertools.chain.from_iterable(edges)));x=np.zeros((len(nodes),len(edges)));label=np.arange(len(nodes))
    for j,(a,b) in enumerate(edges):
        ia,ib=nodes.index(a),nodes.index(b);x[ia,j]=.5;x[ib,j]=-.5;old=label[ib];new=label[ia];label[label==old]=new
    return nodes,x,label

def compile_targets(codec,field,nodes):
    name,lo,hi,K,stride=c.old.FIELDS[field];mask=np.uint64(((1<<(hi-lo))-1)<<lo);out={}
    for node in nodes:
        frames=(codec.book&~mask)|(codec.fragments[field][node]<<np.uint64(lo));out[node]=np.fromiter((codec.inverse[int(f)]+0xac00 for f in frames),dtype=np.uint64,count=11172)
    return out

def events(data,rows,codec,case,targets):
    nodes,x,labels=graph(case['edges']);phi,valid=codec.source(data,rows);y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);value=np.full(len(rows),-1,dtype=np.int16);value[han]=codec.ids[case['field']][y[han]-0xac00];ix=np.flatnonzero(valid&np.isin(value,nodes));r=rows[ix];t=np.searchsorted(nodes,value[ix]);codes=np.stack([targets[node][y[ix]-0xac00] for node in nodes],axis=1);return dict(rows=r,t=t,phi=np.ones(len(r)) if case['kind']=='ROOT' else phi[ix].astype(float),x=x,labels=labels,targets=codes,mask=labels[None,:]==labels[t,None])

def queries(data,rows,evs):
    chunks=[rows.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][rows]]
    for e in evs:chunks.append((e['rows'].astype(np.uint64)[:,None]*np.uint64(o.RADIX)+e['targets']).ravel())
    return np.unique(np.concatenate(chunks))

def pre_prob(data,tr,query):
    h=prev.History(data,tr);rows=(query//np.uint64(o.RADIX)).astype(np.int64);target=query%np.uint64(o.RADIX);p=np.full(len(query),o.UNIFORM);out={}
    for name,alpha in prev.LEVELS:
        ct,n=h.count(data,name,rows,target);active=np.ones(len(rows),dtype=bool) if name in ('U','c1','c2') else data['q'][rows]>=0;p[active]=(ct[active]+alpha*p[active])/(n[active]+alpha)
        if name=='u':out['BASE']=p.copy()
        if name in ('RECENT','PAIR'):out[name]=p.copy()
    return out,h.payload()

def condition(query,prob,e):
    ix=np.searchsorted(query,e['rows'].astype(np.uint64)[:,None]*np.uint64(o.RADIX)+e['targets']);p=prob[ix]*e['mask'];return p/p.sum(axis=1,keepdims=True)

def stats(base,e,v):
    x=e['x'];phi=e['phi'];t=e['t'];score=(x@v)[None,:]*phi[:,None];mass=base*np.exp(score);den=mass.sum(axis=1);p=mass/den[:,None];mean=p@x;loggain=score[np.arange(len(t)),t]-np.log(den);objective=float(loggain.sum())-float(v@v)/2;g=np.sum(phi[:,None]*(x[t]-mean),axis=0)-v;s=p.T@(phi*phi);h=(x.T*s)@x-(mean.T*(phi*phi))@mean+np.eye(len(v));return objective,g,h,loggain

def kkt(v,g):
    pg=g.copy();pg[(v<=-1)&(g<=0)]=0;pg[(v>=1)&(g>=0)]=0;return float(np.max(np.abs(pg)))

def learn(base,e,start):
    v=np.clip(np.asarray(start,dtype=float),-1,1)
    for it in range(80):
        obj,g,h,_=stats(base,e,v)
        if kkt(v,g)<1e-7:return v,it+1,kkt(v,g)
        fixed=((v<=-1)&(g<=0))|((v>=1)&(g>=0));free=np.flatnonzero(~fixed);direction=np.zeros(2);direction[free]=np.linalg.solve(h[np.ix_(free,free)],g[free]);accepted=False
        for scale in (2.**-j for j in range(35)):
            candidate=np.clip(v+scale*direction,-1,1);step=candidate-v;nextobj=stats(base,e,candidate)[0]
            if nextobj>=obj+1e-4*float(g@step)-1e-10:v=candidate;accepted=True;break
        assert accepted,'joint Newton line search failed'
    assert kkt(v,stats(base,e,v)[1])<1e-7,'joint Newton KKT not reached';return v,80,kkt(v,stats(base,e,v)[1])

def cost(k):return 1+3+16+2+10*k+max(k*math.log2(3)+math.log2(67390),.5*k*math.log2(67390))+1+1

def read(p,codec,field,edges,v,phi):
    nodes,x,labels=graph(edges);targets=compile_targets(codec,field,nodes);out=p.copy();pot=x@v
    for label in sorted(set(labels)):
        selected=np.flatnonzero(labels==label);baseglyph=np.flatnonzero(codec.ids[field]==nodes[selected[0]]);ix=np.stack([targets[nodes[i]][baseglyph]-0xac00 for i in selected],axis=1).astype(np.int64);values=p[ix]*np.exp(phi*pot[selected])[None,:];out[ix]=p[ix].sum(axis=1,keepdims=True)*values/values.sum(axis=1,keepdims=True)
    return out

def choices(records,singles,baseline):
    allmodels=[]
    for e in singles:
        if e['protocol']=='PRE':allmodels.append(dict(parent=e['parent'],kind=e['kind'],size=1,indices=[e['index']],gain_bits=e['select_gain_bits'],cost_bits=cost(1)))
    for e in records:allmodels.append(dict(parent=e['parent'],kind=e['kind'],size=2,indices=e['indices'],gain_bits=e['select_gain_bits'],cost_bits=cost(2)))
    out={}
    for par in PARENTS:
        out[par]={};bestroot=max(m['gain_bits'] for m in allmodels if m['parent']==par and m['kind']=='ROOT')
        for kind in ('ROOT','TRUE'):
            es=[m for m in allmodels if m['parent']==par and m['kind']==kind];best=max(es,key=lambda m:(m['gain_bits']-m['cost_bits'],-m['size'],[-i for i in m['indices']]));net=best['gain_bits']-best['cost_bits'];selected=net>1e-9 and (kind=='ROOT' or best['gain_bits']-bestroot>1e-9);out[par][kind]=dict(best,net_bits=net,best_ROOT_raw_gain_bits=bestroot,source_vs_best_ROOT_bits=best['gain_bits']-bestroot,cost_positive_count=sum(m['gain_bits']-m['cost_bits']>1e-9 for m in es),diagnostic_selected=selected,exploratory_whole_bpc=baseline[par]-(best['gain_bits']/21899 if selected else 0.))
    return out
