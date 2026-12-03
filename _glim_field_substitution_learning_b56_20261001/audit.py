"""Independent Unicode/jamo replacement, Counter parent and direct posterior credit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b31_Counter',R/'_glim_normalized_residual_b31_20261001/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.ref

def point(data,rows,y,tables):
    p=np.full(len(rows),o.UNIFORM);out={}
    for name,alpha in (('U',1),('c1',16),('c2',16),('u',32),('RECENT',32),('PAIR',32)):
        ct,total=tables[name];a=np.zeros(len(rows)) if name=='U' else o.address(data,name)[rows];keep=np.ones(len(rows),dtype=bool) if name in ('U','c1','c2') else data['q'][rows]>=0;p[keep]=o.probability(ct,total,a[keep],y[keep],p[keep],alpha)
        if name=='u':out['BASE']=p.copy()
        if name in ('RECENT','PAIR'):out[name]=p.copy()
    return out

def event(data,rows,program,tables):
    y=data['y'][rows];offset=y-0xac00;stride=(588,28,1)[program['field']];size=(19,21,28)[program['field']];value=offset//stride%size;source=data['c1'][rows];keep=(data['q'][rows]>0)&(source>=0xac00)&(source<=0xd7a3)&(y>=0xac00)&(y<=0xd7a3)&np.isin(value,[program['a'],program['b']]);ix=np.flatnonzero(keep);t=(value[ix]==program['a']).astype(float);first=offset[ix]+(program['a']-value[ix])*stride+0xac00;second=offset[ix]+(program['b']-value[ix])*stride+0xac00;P=point(data,rows[ix],first,tables);Q=point(data,rows[ix],second,tables);return dict(ix=ix,t=t,phi=np.where((source[ix]-0xac00)%28!=0,1,-1),doc=data['doc'][rows[ix]],b={name:P[name]/(P[name]+Q[name]) for name in P})

def moments(E,parent,root):
    b=E['b'][parent];t=E['t'];f=np.ones(len(t)) if root else E['phi'];d=E['doc'];g=math.fsum(float(fi)*(float(ti)-float(bi)) for bi,ti,fi in zip(b,t,f));h=math.fsum(float(fi)**2*float(bi)*(1-float(bi)) for bi,fi in zip(b,f));parts=[]
    for v in (0,1):
        ix=np.flatnonzero(d%2==v);parts.append([len(ix),math.fsum(float(f[i])*(float(t[i])-float(b[i])) for i in ix),math.fsum(float(f[i])**2*float(b[i])*(1-float(b[i])) for i in ix)])
    assert abs(sum(p[1] for p in parts)-g)<1e-8 and abs(sum(p[2] for p in parts)-h)<1e-8;return dict(G=g,H=h,N=len(b),half=parts)

def gain(b,t,f,v):
    den=1-b+b*np.exp(f*v);first=b*np.exp(f*v)/den;second=(1-b)/den;return math.fsum(map(float,np.log2(np.where(t,first/b,second/(1-b)))))

def capacity(b,t,f):
    g=math.fsum(float(fi)*(float(ti)-float(bi)) for bi,ti,fi in zip(b,t,f));low=1/(1+(1-b)/b*math.e);high=1/(1+(1-b)/b/math.e);K=math.fsum(map(float,np.minimum(low*(1-low),high*(1-high))));v=max(-1.,min(1.,g/K)) if K else float(np.sign(g));return dict(G=g,K=K,upper_bits=(g*v-K*v*v/2)/math.log(2)+1e-6)

def oracle(b,t,f):
    def d(v):return float((f*(t-b*np.exp(f*v)/(1-b+b*np.exp(f*v)))).sum())
    lo=-1.;hi=1.
    if d(lo)<=0:v=lo
    elif d(hi)>=0:v=hi
    else:
        for _ in range(60):
            m=(lo+hi)/2
            if d(m)>0:lo=m
            else:hi=m
        v=(lo+hi)/2
    val=gain(b,t,f,v);der=d(v);return dict(v=v,gain_bits=val,tangent_upper_bits=val+max(der*(-1-v),der*(1-v),0)/math.log(2)+1e-6)

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());arc=np.load(H/'LEGAL_PROBABILITIES.npz',allow_pickle=False);assert o.sha(H/'LEGAL_PROBABILITIES.npz')==r['archive_sha256'];b55=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());assert json.loads((R/'_glim_field_substitution_input_b55_20261001/AUDIT.json').read_text())['result_sha256']==o.sha(R/'_glim_field_substitution_input_b55_20261001/RESULT.json')==r['original_B55_result_sha256'];eligible=[e for e in b55['programs'][0]['entries'] if e['support']['eligible']];assert len(eligible)==r['eligible_count']==137 and r['registered_count']==759;data,words,meta=o.reconstruct();assert meta==r['metadata'];prev=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prev['inner_fit_doc_indices']));vr=np.flatnonzero(np.isin(data['doc'],prev['inner_select_doc_indices']));ta=tr[data['q'][tr]>=0];va=vr[data['q'][vr]>=0];assert [len(tr),len(ta),len(vr),len(va)]==[r[k] for k in ('fit_whole','fit_active','select_whole','select_active')];tables=ref.build(data,tr);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,parentarc,name)
    baseline=ref.base_p(data,vr,tables);base={name:float((-np.log2(p)).mean()) for name,p in baseline.items()}
    for name in base:close(base[name],r['baseline_whole_bpc'][name],1e-12)
    cost=1+3+16+2+10+max(math.log2(3)+math.log2(len(ta)),.5*math.log2(len(ta)))+1;verified=0
    for source in eligible:
        p=source['program'];E=event(data,ta,p,tables);V=event(data,va,p,tables);assert len(E['ix'])==source['support']['N']
        for parent in ('BASE','RECENT','PAIR'):
            for kind in ('ROOT','TRUE'):
                saved=next(e for e in r['entries'] if e['index']==source['index'] and e['parent']==parent and e['kind']==kind);assert saved['program']==p;root=kind=='ROOT';mom=moments(E,parent,root);assert mom['N']==saved['moments']['N'];close(mom['G'],saved['moments']['G']);close(mom['H'],saved['moments']['H']);assert np.allclose(mom['half'],saved['moments']['half'],atol=1e-6,rtol=0);v=max(-1.,min(1.,mom['G']/(mom['H']+1)));close(v,saved['v'],1e-12);b,t=V['b'][parent],V['t'];f=np.ones(len(t)) if root else V['phi'];val=gain(b,t,f,v);close(val,saved['select_gain_bits']);assert len(t)==saved['select_symbols'];cap=capacity(b,t,f)
                for k in cap:close(cap[k],saved['capacity'][k])
                assert (saved['oracle'] is not None)==(cap['upper_bits']>=cost)
                if saved['oracle'] is not None:
                    opt=oracle(b,t,f)
                    for k in opt:close(opt[k],saved['oracle'][k])
                    upper=opt['tangent_upper_bits']
                else:upper=cap['upper_bits']
                close(upper-cost,saved['net_upper_bits']);verified+=1
    assert verified==len(r['entries'])==822
    for parent in ('BASE','RECENT','PAIR'):
        best_root=max(e['select_gain_bits'] for e in r['entries'] if e['parent']==parent and e['kind']=='ROOT')
        for kind in ('ROOT','TRUE'):
            es=[e for e in r['entries'] if e['parent']==parent and e['kind']==kind];best=max(es,key=lambda e:e['select_gain_bits']);choice=r['models'][parent][kind];assert choice['best_index']==best['index'] and choice['best_program']==best['program'];close(choice['best_gain_bits'],best['select_gain_bits']);close(choice['cost_bits'],cost,1e-12);close(choice['best_net_bits'],best['select_gain_bits']-cost);close(choice['source_vs_best_ROOT_bits'],best['select_gain_bits']-best_root);positive=best['select_gain_bits']-cost>1e-9 and (kind=='ROOT' or best['select_gain_bits']-best_root>1e-9);assert choice['selected_index']==(best['index'] if positive else None);close(choice['selected_gain_bits'],best['select_gain_bits'] if positive else 0.);close(choice['selected_whole_bpc'],base[parent]-choice['selected_gain_bits']/len(vr),1e-12);assert choice['fit_positive_rules']==sum(e['select_gain_bits']-cost>1e-9 for e in es);close(choice['net_upper_max'],max(e['net_upper_bits'] for e in es));assert choice['oracle_opened']==sum(e['oracle'] is not None for e in es) and choice['oracle_positive']==sum(e['oracle'] is not None and e['oracle']['gain_bits']>cost for e in es)
    choice=r['models']['RECENT']['TRUE'];status='FIELD_RELATION_RESIDUAL_EXPLORATORY' if choice['selected_index'] is not None else 'FIELD_COEFFICIENT_LIMITATION' if choice['oracle_positive'] else 'FIELD_COST_CEILING' if choice['net_upper_max']<0 else 'INCONCLUSIVE_BOUND';assert status==r['status'];densecache={};maxerr=0.;g=np.arange(11172)
    for case in r['checks']:
        parent,row=case['parent'],case['row'];key=(parent,row)
        if key not in densecache:densecache[key]=point(data,np.full(11172,row,dtype=np.int64),g+0xac00,tables)[parent]
        p=densecache[key];assert np.allclose(p,arc['parent_'+case['parent_key']],atol=1e-15,rtol=0);program=case['program'];stride=(588,28,1)[program['field']];K=(19,21,28)[program['field']];value=g//stride%K;first=np.flatnonzero(value==program['a']);second=first+(program['b']-program['a'])*stride;valid=data['q'][row]>0 and 0xac00<=data['c1'][row]<=0xd7a3;phi=1 if valid and (int(data['c1'][row])-0xac00)%28 else -1 if valid else 0;assert phi==case['phi'];theta=case['v']*(1 if case['root'] and phi else phi);mass=p[first]+p[second];q=p.copy();fraction=1/(1+p[second]/p[first]*math.exp(-theta));q[first]=mass*fraction;q[second]=mass*(1-fraction);saved=arc[case['key']];err=float(np.max(np.abs(q-saved)));maxerr=max(maxerr,err);assert err<1e-15 and np.all(saved>0);close(float(saved.sum()),float(p.sum()),1e-12);assert np.max(np.abs(saved[first]+saved[second]-mass))<1e-15;other=~np.isin(value,[program['a'],program['b']]);assert np.array_equal(saved[other],p[other]);close(float(saved.sum())+case['outside_mass'],1,1e-12);nonhan=point(data,np.full(3,row,dtype=np.int64),np.asarray([32,65,o.EOS]),tables)[parent];assert np.allclose(nonhan,case['nonhan_parent'],atol=1e-15,rtol=0)
        if not valid or case['v']==0:assert np.allclose(saved,p,atol=1e-15,rtol=0)
        y=int(data['y'][row])
        if valid and 0xac00<=y<=0xd7a3 and value[y-0xac00] in (program['a'],program['b']):
            original=y-0xac00;isfirst=value[original]==program['a'];aa=original if isfirst else original+(program['a']-program['b'])*stride;bb=aa+(program['b']-program['a'])*stride;b0=p[aa]/(p[aa]+p[bb]);expected=(theta if isfirst else 0)-math.log(1-b0+b0*math.exp(theta));close(math.log(saved[original]/p[original]),expected,1e-12)
    c=r['costs'];close(c['program_rule_bits'],cost,1e-12);assert c['coefficient_float_bytes']==8 and c['field_fragments_bytes']==544 and c['canonical_book_bytes']==89376 and c['inverse_dictionary_host_bytes']==b55['costs']['inverse_dictionary_host_bytes'];assert c['parent_array_bytes']==sum(parentarc[n+'_'+k].nbytes for n in tables for k in ('address','total','key','count')) and c['legal_probability_archive_bytes']==(H/'LEGAL_PROBABILITIES.npz').stat().st_size;out=dict(status='PASS',Counter_all_parent_arrays=True,all_822_laws_FITcredit_Compose_SELECTgains_costs_and_bounds=True,all_parent_ROOT_TRUE_choices_and_whole_BPC=True,Unicode_jamo_pair_execution=True,full_actual_parent_Read_cases=len(r['checks']),full_distribution_max_error=maxerr,nonselected_nonHan_EOS_and_invalid_unchanged=True,costs_checked=True,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
