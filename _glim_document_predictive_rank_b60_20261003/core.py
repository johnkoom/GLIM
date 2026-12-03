import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,math
from pathlib import Path
import numpy as np
R=Path(__file__).resolve().parent.parent
s=importlib.util.spec_from_file_location('b58_fixed',R/'_glim_prequential_field_credit_b58_20261002/core.py');prev=importlib.util.module_from_spec(s);s.loader.exec_module(prev);o=prev.o

def gain(b,z,t,f,v):return float(np.sum(t*f*v-np.log(z+b*np.exp(f*v)))/math.log(2))

def trace(b,z,t,f,doc,docorder):
    G=H=0.;N=0;predictive=after=0.;rows=[]
    for d in docorder:
        ix=np.flatnonzero(doc==d);bb,zz,tt,ff=b[ix],z[ix],t[ix],f[ix];dg=float(np.sum(ff*np.where(tt,zz,-bb)));dh=float(np.sum(ff*ff*bb*zz));before=max(-1.,min(1.,G/(H+1)));next_=max(-1.,min(1.,(G+dg)/(H+dh+1)));score=gain(bb,zz,tt,ff,before);wrong=gain(bb,zz,tt,ff,next_);rows.append(dict(doc=int(d),N=len(ix),past_N=N,past_G=G,past_H=H,delta_G=dg,delta_H=dh,v_before=before,v_after=next_,predictive_gain_bits=score,answer_informed_gain_bits=wrong));predictive+=score;after+=wrong;G+=dg;H+=dh;N+=len(ix)
    return dict(G=G,H=H,N=N,final_v=max(-1.,min(1.,G/(H+1))),predictive_gain_bits=predictive,answer_informed_gain_bits=after,documents=rows)

def rank(values):
    values=np.asarray(values,dtype=float);order=np.argsort(values,kind='stable');out=np.empty(len(values));i=0
    while i<len(values):
        j=i+1
        while j<len(values) and values[order[j]]==values[order[i]]:j+=1
        out[order[i:j]]=(i+j-1)/2+1;i=j
    return out

def spearman(a,b):return float(np.corrcoef(rank(a),rank(b))[0,1])

SCORES=dict(FIT='original_fit_objective_nats',PREDICTIVE='predictive_gain_bits',AFTER='answer_informed_gain_bits')

def selection(entries):
    out=[]
    for par in prev.PARENTS:
        for kind in ('ROOT','TRUE'):
            for field in range(3):
                es=[e for e in entries if e['parent']==par and e['kind']==kind and e['program']['field']==field];sets={}
                for name,score in SCORES.items():sets[name]=[e['index'] for e in sorted(es,key=lambda e:(-e[score],e['index']))[:4]]
                out.append(dict(parent=par,kind=kind,field=field,pools=sets))
    return out

def evaluate(entries,sets):
    out={}
    for par in prev.PARENTS:
        out[par]={}
        for kind in ('ROOT','TRUE'):
            es=[e for e in entries if e['parent']==par and e['kind']==kind];truth=[e['reference_select_gain_bits'] for e in es];groups=[s for s in sets if s['parent']==par and s['kind']==kind];record={}
            for name,key in SCORES.items():
                chosen=[idx for g in groups for idx in g['pools'][name]];gains=[next(e['reference_select_gain_bits'] for e in es if e['index']==idx) for idx in chosen];record[name]=dict(spearman=spearman([e[key] for e in es],truth),chosen_indices=chosen,mean_reference_gain_bits=float(np.mean(gains)),max_reference_gain_bits=max(gains),positive_reference_count=sum(g>0 for g in gains))
            out[par][kind]=record
    return out
