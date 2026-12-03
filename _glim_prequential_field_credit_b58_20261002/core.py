import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b56_fixed',R/'_glim_field_substitution_learning_b56_20261001/core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c);o=c.o
s=importlib.util.spec_from_file_location('b57_exact',R/'_glim_exact_fit_credit_b57_20261002/run.py');solver=importlib.util.module_from_spec(s);s.loader.exec_module(solver)
LEVELS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32))
PARENTS=('BASE','RECENT','PAIR');TIME=1<<18

def events(data,rows,codec,eligible):
    phi,valid=codec.source(data,rows);y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);out=[]
    for e in eligible:
        p=e['program'];val=np.full(len(rows),-1,dtype=np.int16);val[han]=codec.ids[p['field']][y[han]-0xac00];take=np.flatnonzero(valid&np.isin(val,[p['a'],p['b']]));r=rows[take];t=(val[take]==p['a']).astype(float);first,second=codec.pairs(p);mate=np.arange(11172);mate[first]=second;mate[second]=first;actual=y[take];other=mate[actual-0xac00].astype(np.uint64)+0xac00;aa=np.where(t,actual,other);bb=np.where(t,other,actual);out.append(dict(index=e['index'],program=p,rows=r,t=t,phi=phi[take],doc=data['doc'][r],first=aa,second=bb))
    return out

def queries(data,tr,evs):
    values=[tr.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][tr]]
    for e in evs:
        for side in ('first','second'):values.append(e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e[side])
    # Include cold start and targets absent from this position, independent of selected events.
    anchors=tr[[0,1,2,len(tr)//2,-1]]
    for y in (32,65,0xac00,0xac01,o.EOS):values.append(anchors.astype(np.uint64)*np.uint64(o.RADIX)+np.uint64(y))
    return np.unique(np.concatenate(values))

class History:
    def __init__(self,data,tr):
        self.levels={};assert len(data['y'])<TIME
        for name,alpha in LEVELS:
            use=tr if name in ('U','c1','c2') else tr[data['q'][tr]>=0];a=np.zeros(len(use),dtype=np.uint64) if name=='U' else o.addresses(data,name)[use];addresses,inv=np.unique(a,return_inverse=True);key=inv.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][use];assert int(key.max())*TIME+int(use.max())<2**64;time=use.astype(np.uint64);self.levels[name]=(addresses,np.sort(inv.astype(np.uint64)*np.uint64(TIME)+time),np.sort(key*np.uint64(TIME)+time))
    def count(self,data,name,rows,target):
        addresses,totals,counts=self.levels[name];a=np.zeros(len(rows),dtype=np.uint64) if name=='U' else o.addresses(data,name)[rows];ix=np.searchsorted(addresses,a);safe=np.minimum(ix,len(addresses)-1);valid=(ix<len(addresses))&(addresses[safe]==a);start=safe.astype(np.uint64)*np.uint64(TIME);time=rows.astype(np.uint64);n=np.searchsorted(totals,start+time,side='left')-np.searchsorted(totals,start,side='left');key=safe.astype(np.uint64)*np.uint64(o.RADIX)+target;start=key*np.uint64(TIME);ct=np.searchsorted(counts,start+time,side='left')-np.searchsorted(counts,start,side='left');return np.where(valid,ct,0),np.where(valid,n,0)
    def predict(self,data,query):
        rows=(query//np.uint64(o.RADIX)).astype(np.int64);target=query%np.uint64(o.RADIX);pre=np.full(len(query),o.UNIFORM);post=pre.copy();out={'PRE':{},'POST':{}};match=(target==data['y'][rows]);active=data['q'][rows]>=0
        for name,alpha in LEVELS:
            ct,n=self.count(data,name,rows,target);use=np.ones(len(query),dtype=bool) if name in ('U','c1','c2') else active;pre[use]=(ct[use]+alpha*pre[use])/(n[use]+alpha);post[use]=(ct[use]+match[use]+alpha*post[use])/(n[use]+1+alpha)
            if name=='u':out['PRE']['BASE']=pre.copy();out['POST']['BASE']=post.copy()
            if name in ('RECENT','PAIR'):out['PRE'][name]=pre.copy();out['POST'][name]=post.copy()
        return out
    def payload(self):return sum(x.nbytes for xs in self.levels.values() for x in xs)

def condition(query,prob,e,parent):
    aa=np.searchsorted(query,e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e['first']);bb=np.searchsorted(query,e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e['second']);p,q=prob[parent][aa],prob[parent][bb];return p/(p+q),q/(p+q)

def derivative(b,z,t,f,v):
    exp=np.exp(f*v);den=z+b*exp;return float(np.sum(f*np.where(t,z/den,-b*exp/den)))-v
def exact(b,z,t,f):
    lo=-1.;hi=1.
    if derivative(b,z,t,f,lo)<=0:return lo
    if derivative(b,z,t,f,hi)>=0:return hi
    for _ in range(50):
        m=(lo+hi)/2
        if derivative(b,z,t,f,m)>0:lo=m
        else:hi=m
    return (lo+hi)/2
def objective(b,z,t,f,v):return float(np.sum(t*f*v-np.log(z+b*np.exp(f*v))))-v*v/2

def summaries(records):
    out={}
    for proto in ('PRE','POST'):
        out[proto]={}
        for parent in PARENTS:
            out[proto][parent]={};root=max(e['select_gain_bits'] for e in records if e['protocol']==proto and e['parent']==parent and e['kind']=='ROOT')
            for kind in ('ROOT','TRUE'):
                es=[e for e in records if e['protocol']==proto and e['parent']==parent and e['kind']==kind];best=max(es,key=lambda e:e['select_gain_bits']);selected=best['net_bits']>1e-9 and (kind=='ROOT' or best['select_gain_bits']-root>1e-9);out[proto][parent][kind]=dict(best_index=best['index'],best_gain_bits=best['select_gain_bits'],best_net_bits=best['net_bits'],cost_bits=c.cost(),source_vs_best_ROOT_bits=best['select_gain_bits']-root,cost_positive_count=sum(e['net_bits']>1e-9 for e in es),diagnostic_selected_index=best['index'] if selected else None)
    return out
