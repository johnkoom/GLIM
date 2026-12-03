import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b55_fixed',ROOT/'_glim_field_substitution_input_b55_20261001/core.py');old=importlib.util.module_from_spec(s);s.loader.exec_module(old)
s2=importlib.util.spec_from_file_location('b53_law',ROOT/'_glim_coda_pair_law_b53_20261001/core.py');law=importlib.util.module_from_spec(s2);s2.loader.exec_module(law)
o=old.old
def point(data,rows,targets,tables):
    p=np.full(len(rows),o.UNIFORM);outputs={}
    for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32)):
        a=np.zeros(len(rows),dtype=np.uint64) if name=='U' else o.addresses(data,name)[rows];active=np.ones(len(rows),dtype=bool) if name in ('U','c1','c2') else data['q'][rows]>=0;p[active]=tables[name].p(a[active],targets[active],p[active],alpha)
        if name=='u':outputs['BASE']=p.copy()
        if name in ('RECENT','PAIR'):outputs[name]=p.copy()
    return outputs

def event(data,rows,codec,program,tables):
    phi,valid=codec.source(data,rows);y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3);value=np.full(len(rows),-1,dtype=np.int16);value[han]=codec.ids[program['field']][y[han]-0xac00];ix=np.flatnonzero(valid&np.isin(value,[program['a'],program['b']]));t=(value[ix]==program['a']).astype(float);first,second=codec.pairs(program);mate=np.arange(11172,dtype=np.int64);mate[first]=second;mate[second]=first;actual=y[ix];sibling=mate[actual-0xac00].astype(np.uint64)+0xac00;a=np.where(t,actual,sibling);b=np.where(t,sibling,actual);P=point(data,rows[ix],a,tables);Q=point(data,rows[ix],b,tables);return dict(ix=ix,t=t,phi=phi[ix],doc=data['doc'][rows[ix]],b={name:P[name]/(P[name]+Q[name]) for name in P})

def statistic(E,parent,root):
    b=E['b'][parent];t=E['t'];phi=np.ones(len(t)) if root else E['phi'];doc=E['doc'];coef,mom=law.learn([(b,t,phi,doc)]);return coef[0],mom[0]
def group(E,parent,root):return (E['b'][parent],E['t'],np.ones(len(E['t'])) if root else E['phi'],E['doc'])
def cost():return 1+3+16+2+10+max(math.log2(3)+math.log2(67390),.5*math.log2(67390))+1
def choose(entries,parent,kind):
    relevant=[e for e in entries if e['parent']==parent and e['kind']==kind];best=max(relevant,key=lambda e:e['select_gain_bits']);other=max((e['select_gain_bits'] for e in entries if e['parent']==parent and e['kind']=='ROOT'),default=0.);net=best['select_gain_bits']-cost();selected=net>1e-9 and (kind=='ROOT' or best['select_gain_bits']-other>1e-9);return dict(best_index=best['index'],best_program=best['program'],best_gain_bits=best['select_gain_bits'],cost_bits=cost(),best_net_bits=net,source_vs_best_ROOT_bits=best['select_gain_bits']-other,selected_index=best['index'] if selected else None,selected_gain_bits=best['select_gain_bits'] if selected else 0.,fit_positive_rules=sum(e['select_gain_bits']-cost()>1e-9 for e in relevant),net_upper_max=max(e['net_upper_bits'] for e in relevant),oracle_opened=sum(e['oracle'] is not None for e in relevant),oracle_positive=sum(e['oracle'] is not None and e['oracle']['gain_bits']>cost() for e in relevant))
