import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools,json,math
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.optimize import root,brentq
from scipy.special import logsumexp
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b58_independent',R/'_glim_prequential_field_credit_b58_20261002/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o
RADIX=1<<21;PARENTS=('BASE','RECENT','PAIR');LEVELS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32))

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def pools(old):
    registry=[];cases=[]
    for par in PARENTS:
        for kind in ('ROOT','TRUE'):
            for field in range(3):
                es=[e for e in old['entries'] if e['protocol']=='PRE' and e['parent']==par and e['kind']==kind and e['program']['field']==field];top=sorted(es,key=lambda e:(-e['fit_objective_nats'],e['index']))[:4];registry.append(dict(parent=par,kind=kind,field=field,indices=[e['index'] for e in top],fit_scores=[e['fit_objective_nats'] for e in top]))
                for aa,bb in itertools.combinations(sorted(top,key=lambda e:e['index']),2):cases.append(dict(parent=par,kind=kind,field=field,indices=[aa['index'],bb['index']],edges=[[aa['program']['a'],aa['program']['b']],[bb['program']['a'],bb['program']['b']]],naive_v=[aa['v'],bb['v']]))
    return registry,cases

def topology(edges):
    nodes=sorted({v for edge in edges for v in edge});groups=[set(edge) for edge in edges];assert len(edges)==len({tuple(edge) for edge in edges})
    while True:
        merged=False
        for i in range(len(groups)):
            for j in range(i+1,len(groups)):
                if groups[i]&groups[j]:groups[i]|=groups[j];groups.pop(j);merged=True;break
            if merged:break
        if not merged:break
    labels=np.asarray([min(g) for n in nodes for g in groups if n in g]);features=np.asarray([[.5 if n==a else -.5 if n==b else 0. for a,b in edges] for n in nodes]);return nodes,features,labels

def events(data,rows,case):
    y=data['y'][rows].astype(np.int64);src=data['c1'][rows];stride=(588,28,1)[case['field']];size=(19,21,28)[case['field']];value=(y-0xac00)//stride%size;nodes,x,labels=topology(case['edges']);valid=(data['q'][rows]>0)&(src>=0xac00)&(src<=0xd7a3)&(y>=0xac00)&(y<=0xd7a3)&np.isin(value,nodes);ix=np.flatnonzero(valid);rr=rows[ix];t=np.searchsorted(nodes,value[ix]);target=np.stack([y[ix]+(n-value[ix])*stride for n in nodes],axis=1).astype(np.uint64);return dict(rows=rr,t=t,phi=np.ones(len(ix)) if case['kind']=='ROOT' else np.where((src[ix]-0xac00)%28!=0,1.,-1.),x=x,labels=labels,targets=target,mask=labels[None,:]==labels[t,None])

def query(data,rows,evs):
    chunks=[rows.astype(np.uint64)*np.uint64(RADIX)+data['y'][rows]]
    for e in evs:chunks.append((e['rows'].astype(np.uint64)[:,None]*np.uint64(RADIX)+e['targets']).ravel())
    return np.unique(np.concatenate(chunks))

def replay(data,tr,q):
    counts={n:Counter() for n,a in LEVELS};totals={n:Counter() for n,a in LEVELS};out={p:np.empty(len(q)) for p in PARENTS};addresses={n:np.zeros(len(data['y']),dtype=np.uint64) if n=='U' else o.address(data,n) for n,a in LEVELS};cursor=0
    for rr in tr:
        row=int(rr);actual=int(data['y'][row]);active=data['q'][row]>=0;end=cursor
        while end<len(q) and int(q[end]//np.uint64(RADIX))==row:end+=1
        for i in range(cursor,end):
            y=int(q[i]%np.uint64(RADIX));p=o.UNIFORM
            for name,alpha in LEVELS:
                if name in ('U','c1','c2') or active:
                    address=int(addresses[name][row]);p=(counts[name][address,y]+alpha*p)/(totals[name][address]+alpha)
                if name=='u':out['BASE'][i]=p
                if name in ('RECENT','PAIR'):out[name][i]=p
        cursor=end
        for name,alpha in LEVELS:
            if name in ('U','c1','c2') or active:
                address=int(addresses[name][row]);counts[name][address,actual]+=1;totals[name][address]+=1
    assert cursor==len(q);return out,{n:(counts[n],totals[n]) for n,a in LEVELS}

def conditional(q,prob,e):
    keys=e['rows'].astype(np.uint64)[:,None]*np.uint64(RADIX)+e['targets'];ix=np.searchsorted(q,keys);assert np.array_equal(q[ix],keys);p=prob[ix]*e['mask'];return p/p.sum(axis=1,keepdims=True)

def stats(base,e,v):
    x=e['x'];phi=e['phi'];t=e['t'];score=np.outer(phi,x@v);logs=np.full(base.shape,-np.inf);np.log(base,out=logs,where=base>0);normalizer=logsumexp(logs+score,axis=1);prob=np.exp(logs+score-normalizer[:,None]);mean=prob@x;logratio=score[np.arange(len(t)),t]-normalizer;obj=math.fsum(map(float,logratio))-.5*float(v@v);g=np.asarray([math.fsum(map(float,phi*(x[t,j]-mean[:,j])))-v[j] for j in range(2)]);h=np.asarray([[math.fsum(map(float,phi*phi*((prob@(x[:,i]*x[:,j]))-mean[:,i]*mean[:,j])))+int(i==j) for j in range(2)] for i in range(2)]);return obj,g,h,logratio

def kkt(v,g):return max(abs(float(g[i])) if (-1<v[i]<1) else max(float(g[i]),0.) if v[i]==-1 else max(-float(g[i]),0.) for i in range(2))

def solve(base,e,start):
    answer=root(lambda v:stats(base,e,v)[1],np.asarray(start,dtype=float),jac=lambda v:-stats(base,e,v)[2],method='hybr',options=dict(xtol=1e-10));v=answer.x
    if np.all(np.isfinite(v)) and np.all((v>-1)&(v<1)) and np.max(np.abs(stats(base,e,v)[1]))<1e-7:return v
    candidates=[]
    for fixed in range(2):
        free=1-fixed
        for face in (-1.,1.):
            def gradient(value):
                v=np.zeros(2);v[fixed]=face;v[free]=value;return stats(base,e,v)[1][free]
            value=-1. if gradient(-1.)<=0 else 1. if gradient(1.)>=0 else brentq(gradient,-1.,1.,xtol=1e-13);v=np.zeros(2);v[fixed]=face;v[free]=value;candidates.append(v)
    best=max(candidates,key=lambda v:stats(base,e,v)[0]);assert kkt(best,stats(base,e,best)[1])<1e-7;return best

def cost(k):return 1+3+16+2+10*k+max(k*math.log2(3)+math.log2(67390),.5*k*math.log2(67390))+1+1

def dense(p,field,edges,v,phi):
    nodes,x,labels=topology(edges);stride=(588,28,1)[field];size=(19,21,28)[field];g=np.arange(11172);role=g//stride%size;out=p.copy();potential=x@v
    for label in sorted(set(labels)):
        positions=np.flatnonzero(labels==label);anchor=nodes[positions[0]];base=np.flatnonzero(role==anchor);ids=np.stack([base+(nodes[j]-anchor)*stride for j in positions],axis=1);logweight=np.log(p[ids])+phi*potential[positions][None,:];prob=np.exp(logweight-logsumexp(logweight,axis=1)[:,None]);out[ids]=p[ids].sum(axis=1,keepdims=True)*prob
        assert np.max(np.abs(out[ids].sum(axis=1)-p[ids].sum(axis=1)))<1e-15
    assert np.array_equal(out[~np.isin(role,nodes)],p[~np.isin(role,nodes)]);return out

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());oldpath=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert o.sha(oldpath/'RESULT.json')==r['original_B58_result_sha256']==json.loads((oldpath/'AUDIT.json').read_text())['result_sha256'];assert o.sha(oldpath/'AUDIT.json')==r['original_B58_audit_sha256'];assert o.sha(H/'PROBABILITIES.npz')==r['probabilities_sha256'];arc=np.load(H/'PROBABILITIES.npz',allow_pickle=False);registry,cases=pools(old);assert registry==r['shortlist'] and len(cases)==len(r['entries'])==108;data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prior['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert [len(tr),len(ta),len(vr),len(va)]==[r[k] for k in ('fit_whole','fit_active','select_whole','select_active')];F=[events(data,ta,case) for case in cases];V=[events(data,va,case) for case in cases];q=query(data,tr,F);vq=query(data,vr,V);assert np.array_equal(q,arc['query']) and np.array_equal(vq,arc['select_query']);probs,tables=replay(data,tr,q);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,parentarc,name)
    vp=ref.ref.ref.point(data,(vq//np.uint64(RADIX)).astype(np.int64),vq%np.uint64(RADIX),tables);maxperror=0.
    for par in PARENTS:
        for p,saved in ((probs[par],arc['PRE_'+par]),(vp[par],arc['SELECT_'+par])):
            error=float(np.max(np.abs(p-saved)));maxperror=max(maxperror,error);assert error<1e-14 and np.all(p>0)
    maxcoef=0.;connected=disjoint=0
    for i,(case,e,ve,saved) in enumerate(zip(cases,F,V,r['entries'])):
        for key in ('parent','kind','field','indices','edges','naive_v'):assert case[key]==saved[key]
        assert saved['case_index']==i and saved['nodes']==topology(case['edges'])[0];b=conditional(q,probs[case['parent']],e);bv=conditional(vq,vp[case['parent']],ve);naive=np.asarray(case['naive_v']);v=solve(b,e,naive);maincoef=np.asarray(saved['v']);diff=float(np.max(np.abs(v-maincoef)));maxcoef=max(maxcoef,diff);assert diff<2e-7;obj,g,h,logs=stats(b,e,maincoef);naiveobj=stats(b,e,naive)[0];close(obj,saved['fit_objective_nats']);close(naiveobj,saved['naive_fit_objective_nats']);close(obj-naiveobj,saved['joint_fit_improvement_nats']);assert obj>=naiveobj-1e-7;assert np.max(np.abs(g-np.asarray(saved['fit_gradient'])))<1e-6;close(kkt(maincoef,g),saved['fit_KKT']);assert kkt(maincoef,g)<1.01e-7;assert np.min(np.linalg.eigvalsh(h))>=1-1e-7;gain=math.fsum(map(float,stats(bv,ve,maincoef)[3]))/math.log(2);ngain=math.fsum(map(float,stats(bv,ve,naive)[3]))/math.log(2);close(gain,saved['select_gain_bits']);close(ngain,saved['naive_select_gain_bits']);close(gain-ngain,saved['joint_minus_naive_gain_bits']);close(saved['cost_bits'],cost(2),1e-12);close(saved['net_bits'],gain-cost(2));assert len(e['t'])==saved['fit_symbols'] and len(ve['t'])==saved['select_symbols'];isconnected=len(saved['nodes'])==3;assert isconnected==saved['connected']
        if isconnected:connected+=1
        else:disjoint+=1;assert np.max(np.abs(maincoef-naive))<2e-7;close(gain,ngain,1e-5)
    baseline=ref.ref.ref.ref.base_p(data,vr,tables)
    for par in PARENTS:close(float(-np.log2(baseline[par]).mean()),r['baseline_whole_select_bpc'][par],1e-12)
    allmodels=[dict(parent=e['parent'],kind=e['kind'],size=1,indices=[e['index']],gain_bits=e['select_gain_bits'],cost_bits=cost(1)) for e in old['entries'] if e['protocol']=='PRE'];allmodels.extend(dict(parent=e['parent'],kind=e['kind'],size=2,indices=e['indices'],gain_bits=e['select_gain_bits'],cost_bits=cost(2)) for e in r['entries'])
    for par in PARENTS:
        bestroot=max(m['gain_bits'] for m in allmodels if m['parent']==par and m['kind']=='ROOT')
        for kind in ('ROOT','TRUE'):
            es=[m for m in allmodels if m['parent']==par and m['kind']==kind];best=max(es,key=lambda m:(m['gain_bits']-m['cost_bits'],-m['size'],[-i for i in m['indices']]));summ=r['choices'][par][kind]
            for key in best:assert summ[key]==best[key]
            net=best['gain_bits']-best['cost_bits'];selected=net>1e-9 and (kind=='ROOT' or best['gain_bits']>bestroot+1e-9);close(net,summ['net_bits']);close(bestroot,summ['best_ROOT_raw_gain_bits']);close(best['gain_bits']-bestroot,summ['source_vs_best_ROOT_bits']);assert selected==summ['diagnostic_selected'];assert summ['cost_positive_count']==sum(m['gain_bits']-m['cost_bits']>1e-9 for m in es);close(r['baseline_whole_select_bpc'][par]-(best['gain_bits']/len(vr) if selected else 0),summ['exploratory_whole_bpc'],1e-12)
    p=np.arange(1,11173,dtype=float);p/=p.sum();maxdense=0.
    for check in r['checks']:
        q_=dense(p,check['field'],check['edges'],np.asarray(check['v']),check['phi']);err=float(np.max(np.abs(q_-arc[check['key']])));maxdense=max(maxdense,err);assert err<1e-15 and abs(q_.sum()-1)<1e-12 and np.all(q_>0);reverse=dense(p,check['field'],check['edges'][::-1],np.asarray(check['v'])[::-1],check['phi']);assert np.max(np.abs(q_-reverse))<1e-15
        if check['phi']==0:assert np.max(np.abs(q_-p))<1e-15
        for edge in check['edges']:
            v=np.asarray([.43]);single=dense(p,check['field'],[edge],v,-1);stride=(588,28,1)[check['field']];size=(19,21,28)[check['field']];g=np.arange(11172);aa=np.flatnonzero(g//stride%size==edge[0]);bb=aa+(edge[1]-edge[0])*stride;expected=p.copy();mass=p[aa]+p[bb];den=p[aa]*math.exp(-.43)+p[bb];expected[aa]=mass*p[aa]*math.exp(-.43)/den;expected[bb]=mass*p[bb]/den;assert np.max(np.abs(single-expected))<1e-15
    costs=r['costs'];close(costs['single_bits'],cost(1),1e-12);close(costs['joint_bits'],cost(2),1e-12);assert costs['query_payload_bytes']==q.nbytes+vq.nbytes;assert costs['probability_payload_bytes']==sum(v.nbytes for v in probs.values())+sum(v.nbytes for v in vp.values());assert costs['history_payload_bytes']==sum(parentarc[n+'_address'].nbytes+2*(len(tr) if n in ('U','c1','c2') else len(ta))*8 for n,a in LEVELS);assert costs['coefficient_payload_bytes']==108*16;assert costs['parent_arrays_bytes']==sum(parentarc[n+'_'+k].nbytes for n,a in LEVELS for k in ('address','total','key','count'));assert costs['compiled_targets_bytes']==sum(len({n for case in cases if case['field']==k for edge in case['edges'] for n in edge})*11172*8 for k in range(3));assert costs['archive_bytes']==(H/'PROBABILITIES.npz').stat().st_size;status='JOINT_FIELD_EXPLORATORY_SIGNAL' if r['choices']['RECENT']['TRUE']['diagnostic_selected'] else 'NO_GAIN_IN_JOINT_FIELD_SCOPE';assert status==r['status'];out=dict(status='PASS',FIT_only_pools_and_all_108_joint_models=True,Counter_PRE_and_fullFIT_all_query_probabilities=True,Unicode_graph_and_single_edge_equivalence=True,independent_interior_root_or_four_exact_faces=True,joint_KKT_strict_concavity_and_naive_comparison=True,full_11172_mass_and_order_invariance=True,costs_and_choice_baseline_hashes=True,connected_cases=connected,disjoint_cases=disjoint,max_probability_error=maxperror,max_coefficient_error=maxcoef,max_dense_error=maxdense,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
