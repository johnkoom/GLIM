import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b57_ref',R/'_glim_exact_fit_credit_b57_20261002/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o
LEVELS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32));PARENTS=('BASE','RECENT','PAIR')

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def derivative(b,z,t,f,v):
    exp=np.exp(f*v);den=z+b*exp;g=math.fsum(map(float,f*np.where(t,z/den,-b*exp/den)))-v;h=math.fsum(map(float,f*f*b*z*exp/(den*den)))+1;return g,h
def solve(b,z,t,f):
    low=-1.;high=1.
    if derivative(b,z,t,f,low)[0]<=0:return low
    if derivative(b,z,t,f,high)[0]>=0:return high
    v=0.
    for _ in range(45):
        d,h=derivative(b,z,t,f,v)
        if abs(d)<1e-10:return v
        if d>0:low=v
        else:high=v
        proposal=v+d/h;v=proposal if low<proposal<high else (low+high)/2
    assert abs(derivative(b,z,t,f,v)[0])<1e-7;return v

def make_events(data,ta,eligible):
    events=[];source=data['c1'][ta];y=data['y'][ta];valid=(data['q'][ta]>0)&(source>=0xac00)&(source<=0xd7a3)&(y>=0xac00)&(y<=0xd7a3)
    for e in eligible:
        p=e['program'];stride=(588,28,1)[p['field']];size=(19,21,28)[p['field']];values=(y.astype(np.int64)-0xac00)//stride%size;ix=np.flatnonzero(valid&np.isin(values,[p['a'],p['b']]));rows=ta[ix];offset=y[ix].astype(np.int64);a=offset+(p['a']-values[ix])*stride;b=offset+(p['b']-values[ix])*stride;events.append(dict(index=e['index'],program=p,rows=rows,t=(values[ix]==p['a']).astype(float),phi=np.where((source[ix]-0xac00)%28!=0,1,-1),first=a.astype(np.uint64),second=b.astype(np.uint64)));assert len(ix)==e['support']['N']
    return events

def make_query(data,tr,evs):
    chunks=[tr.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][tr]]
    for e in evs:
        chunks.extend(e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e[x] for x in ('first','second'))
    for y in (32,65,0xac00,0xac01,o.EOS):chunks.append(tr[[0,1,2,len(tr)//2,-1]].astype(np.uint64)*np.uint64(o.RADIX)+np.uint64(y))
    return np.unique(np.concatenate(chunks))

def replay(data,tr,query):
    counts={n:Counter() for n,a in LEVELS};totals={n:Counter() for n,a in LEVELS};out={proto:{par:np.empty(len(query)) for par in PARENTS} for proto in ('PRE','POST')};addresses={n:np.zeros(len(data['y']),dtype=np.uint64) if n=='U' else o.address(data,n) for n,a in LEVELS};cursor=0
    for row_ in tr:
        row=int(row_);actual=int(data['y'][row]);active=data['q'][row]>=0;end=cursor
        while end<len(query) and int(query[end]//np.uint64(o.RADIX))==row:end+=1
        for i in range(cursor,end):
            target=int(query[i]%np.uint64(o.RADIX));pre=post=o.UNIFORM
            for name,alpha in LEVELS:
                if name in ('U','c1','c2') or active:
                    address=int(addresses[name][row]);n=totals[name][address];ct=counts[name][address,target];pre=(ct+alpha*pre)/(n+alpha);post=(ct+int(target==actual)+alpha*post)/(n+1+alpha)
                if name=='u':out['PRE']['BASE'][i]=pre;out['POST']['BASE'][i]=post
                if name in ('RECENT','PAIR'):out['PRE'][name][i]=pre;out['POST'][name][i]=post
            assert pre>0 and post>0
        cursor=end
        # No target has been written before the predictions for this row.
        for name,alpha in LEVELS:
            if name in ('U','c1','c2') or active:
                address=int(addresses[name][row]);counts[name][address,actual]+=1;totals[name][address]+=1
    assert cursor==len(query);return out,{n:(counts[n],totals[n]) for n,a in LEVELS}

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());arc=np.load(H/'PROBABILITIES.npz',allow_pickle=False);assert o.sha(H/'PROBABILITIES.npz')==r['probabilities_sha256'];oldpath=R/'_glim_exact_fit_credit_b57_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert o.sha(oldpath/'RESULT.json')==r['original_B57_result_sha256']==json.loads((oldpath/'AUDIT.json').read_text())['result_sha256'];assert o.sha(oldpath/'AUDIT.json')==r['original_B57_audit_sha256'];assert o.sha(R/'_glim_field_substitution_learning_b56_20261001/RESULT.json')==r['original_B56_result_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());input_=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input_['programs'][0]['entries'] if e['support']['eligible']];assert len(eligible)==r['eligible_count']==137;tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert [len(tr),len(ta),len(vr),len(va)]==[r[k] for k in ('fit_whole','fit_active','select_whole','select_active')];evs=make_events(data,ta,eligible);query=make_query(data,tr,evs);assert np.array_equal(query,arc['query']) and len(query)==r['query_count'];probs,tables=replay(data,tr,query);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,parentarc,name)
    maxerr=0.
    for proto in ('PRE','POST'):
        for par in PARENTS:
            diff=float(np.max(np.abs(probs[proto][par]-arc[proto+'_'+par])));maxerr=max(maxerr,diff);assert diff<1e-14;assert np.all(probs[proto][par]>0)
    lookup={(e['protocol'],e['parent'],e['kind'],e['index']):e for e in r['entries']};original={(e['parent'],e['kind'],e['index']):e for e in old['entries']};cost=1+3+16+2+10+max(math.log2(3)+math.log2(len(ta)),.5*math.log2(len(ta)))+1;total=0;maxvdiff=0.
    for e in evs:
        V=ref.ref.event(data,va,e['program'],tables);aa=np.searchsorted(query,e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e['first']);bb=np.searchsorted(query,e['rows'].astype(np.uint64)*np.uint64(o.RADIX)+e['second'])
        for proto in ('PRE','POST'):
            for par in PARENTS:
                p,q=probs[proto][par][aa],probs[proto][par][bb];b,z=p/(p+q),q/(p+q);t=e['t']
                for kind in ('ROOT','TRUE'):
                    saved=lookup[proto,par,kind,e['index']];assert saved['program']==e['program'];f=np.ones(len(t)) if kind=='ROOT' else e['phi'];v=solve(b,z,t,f);maxvdiff=max(maxvdiff,abs(v-saved['v']));close(v,saved['v'],1e-10);close(math.fsum(map(float,f*np.where(t,z,-b))),saved['G']);close(math.fsum(map(float,f*f*b*z)),saved['H']);assert len(t)==saved['N'];den=z+b*np.exp(f*v);obj=math.fsum(map(float,np.log(np.where(t,np.exp(f*v)/den,1/den))))-v*v/2;close(obj,saved['fit_objective_nats']);assert obj>=-1e-7;d=derivative(b,z,t,f,v)[0];close(d,saved['fit_derivative']);assert abs(d)<1e-7 if -1<v<1 else d<=0 if v==-1 else d>=0;fv=np.ones(len(V['t'])) if kind=='ROOT' else V['phi'];gain=ref.ref.gain(V['b'][par],V['t'],fv,v);close(gain,saved['select_gain_bits']);close(gain-cost,saved['net_bits']);orig=original[par,kind,e['index']];close(orig['exact_v'],saved['static_v'],1e-12);close(orig['exact_select_gain_bits'],saved['static_select_gain_bits'],1e-12);close(gain-orig['exact_select_gain_bits'],saved['gain_minus_static_bits']);total+=1
    assert total==len(lookup)==len(r['entries'])==1644
    for proto in ('PRE','POST'):
        for par in PARENTS:
            root=max(e['select_gain_bits'] for e in r['entries'] if e['protocol']==proto and e['parent']==par and e['kind']=='ROOT')
            for kind in ('ROOT','TRUE'):
                es=[e for e in r['entries'] if e['protocol']==proto and e['parent']==par and e['kind']==kind];best=max(es,key=lambda e:e['select_gain_bits']);summ=r['summaries'][proto][par][kind];assert summ['best_index']==best['index'];close(summ['best_gain_bits'],best['select_gain_bits']);close(summ['best_net_bits'],best['net_bits']);close(summ['cost_bits'],cost,1e-12);close(summ['source_vs_best_ROOT_bits'],best['select_gain_bits']-root);assert summ['cost_positive_count']==sum(e['net_bits']>1e-9 for e in es);selected=best['net_bits']>1e-9 and (kind=='ROOT' or best['select_gain_bits']-root>1e-9);assert summ['diagnostic_selected_index']==(best['index'] if selected else None)
    actual=np.searchsorted(query,tr.astype(np.uint64)*np.uint64(o.RADIX)+data['y'][tr])
    for proto in ('PRE','POST'):
        for par in PARENTS:close(math.fsum(map(float,-np.log2(probs[proto][par][actual])))/len(tr),r['teacher_fit_diagnostic_bpc'][proto][par],1e-12)
    baseline=ref.ref.ref.base_p(data,vr,tables)
    for par in PARENTS:close(float(-np.log2(baseline[par]).mean()),r['baseline_whole_select_bpc'][par],1e-12)
    assert r['costs']['query_payload_bytes']==query.nbytes;assert r['costs']['probability_payload_bytes']==sum(p.nbytes for dic in probs.values() for p in dic.values());assert r['costs']['coefficient_payload_bytes']==1644*8;assert r['costs']['archive_bytes']==(H/'PROBABILITIES.npz').stat().st_size;assert r['costs']['parent_arrays_bytes']==sum(parentarc[n+'_'+k].nbytes for n,a in LEVELS for k in ('address','total','key','count'));status='PREQUENTIAL_FIELD_EXPLORATORY_SIGNAL' if r['summaries']['PRE']['RECENT']['TRUE']['diagnostic_selected_index'] is not None else 'NO_GAIN_IN_PREQUENTIAL_FIELD_SCOPE';assert r['status']==status;out=dict(status='PASS',Counter_chronological_before_after_all_queries=True,all_six_final_tables=True,all_1644_Unicode_pair_exact_FIT_optima_gain_costs=True,independent_Newton=True,baseline_and_static_hashes_unchanged=True,max_probability_error=maxerr,max_coefficient_error=maxvdiff,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
