import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,statistics
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b59_Counter',R/'_glim_joint_field_graph_b59_20261002/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o
s=importlib.util.spec_from_file_location('b61_trial',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
RADIX=1<<21;PARENTS=('BASE','RECENT','PAIR')

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def gain(b,z,t,f,v):
    exp=np.exp(f*v);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def check_case(b,z,t,f,fold,saved):
    total=0.;error=0.
    for k in (0,1):
        use=fold==k;held=~use;bb,zz,tt,ff=b[use],z[use],t[use],f[use];v=ref.ref.solve(bb,zz,tt,ff);row=saved['folds'][k];error=max(error,abs(v-row['v']));close(v,row['v'],1e-9);assert row['train_fold']==k and row['held_fold']==1-k and row['train_N']==int(use.sum()) and row['held_N']==int(held.sum());obj=gain(bb,zz,tt,ff,v)*math.log(2)-.5*v*v;close(obj,row['fit_objective_nats']);d=ref.ref.derivative(bb,zz,tt,ff,row['v'])[0];close(d,row['fit_derivative']);kkt=abs(d) if -1<row['v']<1 else max(d,0.) if row['v']==-1 else max(-d,0.);close(kkt,row['KKT']);assert kkt<1e-7;g=gain(b[held],z[held],t[held],f[held],v);close(g,row['held_gain_bits']);total+=g
    close(total,saved['cross_pair_gain_bits']);return error

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());oldpath=R/'_glim_prequential_field_credit_b58_20261002';old=json.loads((oldpath/'RESULT.json').read_text());assert r['original_B58_result_sha256']==o.sha(oldpath/'RESULT.json')==json.loads((oldpath/'AUDIT.json').read_text())['result_sha256'];assert r['original_B58_audit_sha256']==o.sha(oldpath/'AUDIT.json');assert r['original_B60_result_sha256']==o.sha(R/'_glim_document_predictive_rank_b60_20261003/RESULT.json');assert r['reused_probability_archive_sha256']==o.sha(oldpath/'PROBABILITIES.npz')==old['probabilities_sha256'];assert r['partition_sha256']==o.sha(H/'PARTITIONS.npz');data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];assert len(eligible)==137;tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];parts=np.load(H/'PARTITIONS.npz',allow_pickle=False);offset=np.arange(11172);roles=(offset//588,offset//28%21,offset%28);referencefolds={};referencegroups={}
    for k in range(3):
        other=[j for j in range(3) if j!=k];fold=(roles[other[0]]+roles[other[1]])%2;group=roles[other[0]]*(19,21,28)[other[1]]+roles[other[1]];frame=parts['frame_'+str(k)];assert np.array_equal(fold,parts['fold_'+str(k)]);assert len(np.unique(frame))==len(np.unique(group));assert len(set(zip(map(int,frame),map(int,group))))==len(np.unique(group));referencefolds[k]=fold;referencegroups[k]=group
    evs=ref.ref.make_events(data,ta,eligible);q=ref.ref.make_query(data,tr,evs);arc=np.load(oldpath/'PROBABILITIES.npz',allow_pickle=False);assert np.array_equal(q,arc['query']);probs,tables=ref.replay(data,tr,q);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(counts,totals) in tables.items():o.verify_table(counts,parentarc,name)
    maxprob=0.
    for par in PARENTS:
        err=float(np.max(np.abs(probs[par]-arc['PRE_'+par])));assert err<1e-14;maxprob=max(maxprob,err)
    saved={(e['parent'],e['kind'],e['index']):e for e in r['entries']};original={(e['parent'],e['kind'],e['index']):e for e in old['entries'] if e['protocol']=='PRE'};assert len(saved)==len(r['entries'])==822;maxcoef=0.;witnesses=[];seen=set()
    for e in evs:
        k=e['program']['field'];first=(e['first']-0xac00).astype(int);second=(e['second']-0xac00).astype(int);fl=referencefolds[k][first];gr=referencegroups[k][first];assert np.array_equal(fl,referencefolds[k][second]) and np.array_equal(gr,referencegroups[k][second]);groups0=set(map(int,gr[fl==0]));groups1=set(map(int,gr[fl==1]));assert not groups0&groups1;foldsupport=[]
        for j in (0,1):
            use=fl==j;cells=[int(sum(bool(u and p==src and t==target) for u,p,t in zip(use,e['phi'],e['t']))) for src in (-1,1) for target in (1,0)];foldsupport.append(dict(fold=j,N=int(use.sum()),distinct_pairs=len(set(map(int,gr[use]))),cells=cells))
        support=dict(folds=foldsupport,eligible=all(x['N']>=512 and x['distinct_pairs']>=4 and min(x['cells'])>=32 for x in foldsupport));aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second'])
        for par in PARENTS:
            p,z_=probs[par][aa],probs[par][bb];b,z=p/(p+z_),z_/(p+z_)
            for kind in ('ROOT','TRUE'):
                row=saved[par,kind,e['index']];assert row['program']==e['program'] and row['N']==len(e['t']) and row['support']==support;f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];maxcoef=max(maxcoef,check_case(b,z,e['t'],f,fl,row));orig=original[par,kind,e['index']];close(row['original_full_v'],orig['v'],1e-12);close(row['full_IN_gain_bits'],gain(b,z,e['t'],f,orig['v']));close(row['full_IN_gain_bits']*math.log(2),orig['fit_objective_nats']+.5*orig['v']**2);witness=(kind,k)
                if par=='RECENT' and witness not in seen:
                    seen.add(witness);changed=e['t'].copy();changed[fl==1]=1-changed[fl==1];a=trial.crossfit(b,z,e['t'],f,fl);alter=trial.crossfit(b,z,changed,f,fl);assert a['folds'][0]['v']==alter['folds'][0]['v'];witnesses.append(dict(kind=kind,field=k,index=e['index']))
    for par in PARENTS:
        cases=[e for e in r['entries'] if e['parent']==par and e['kind']=='TRUE' and e['support']['eligible']];roots={e['index']:e for e in r['entries'] if e['parent']==par and e['kind']=='ROOT'};summ=r['summaries'][par];assert summ['supported_rules']==len(cases) and summ['supported_by_field']==[sum(e['program']['field']==k for e in cases) for k in range(3)]
        if cases:
            values=[e['cross_pair_gain_bits']/e['N'] for e in cases];delta=[(e['cross_pair_gain_bits']-roots[e['index']]['cross_pair_gain_bits'])/e['N'] for e in cases];close(summ['median_TRUE_gain_per_event'],statistics.median(values),1e-12);close(summ['median_TRUE_minus_ROOT_per_event'],statistics.median(delta),1e-12);assert summ['TRUE_positive_rules']==sum(x>0 for x in values) and summ['TRUE_above_ROOT_rules']==sum(x>0 for x in delta);close(summ['median_TRUE_full_IN_gain_per_event'],statistics.median([e['full_IN_gain_bits']/e['N'] for e in cases]),1e-12)
    primary=r['summaries']['RECENT'];enough=primary['supported_rules']>=16;positive=enough and primary['median_TRUE_gain_per_event']>0;relative=enough and primary['median_TRUE_minus_ROOT_per_event']>0;assert r['criteria']==dict(sufficient_support=enough,median_TRUE_positive=positive,median_TRUE_above_ROOT=relative);assert r['status']==('INCONCLUSIVE_PAIR_SUPPORT' if not enough else 'LIMITED_UNSEEN_PAIR_TRANSFER' if positive and relative else 'NO_GAIN_IN_UNSEEN_PAIR_SCOPE');n=1000;fold=np.repeat(np.arange(2),n);phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),2);t=(phi>0).astype(float);t[np.arange(2*n)%5==0]=1-t[np.arange(2*n)%5==0];conflict=t.copy();conflict[fold==1]=1-conflict[fold==1];null=(np.arange(2*n)%4<2).astype(float);b=z=np.full(2*n,.5)
    for name,target in (('POSITIVE',t),('NULL',null),('CONFLICT',conflict)):check_case(b,z,target,phi,fold,r['synthetic'][name])
    assert r['synthetic']['POSITIVE']['cross_pair_gain_bits']>0 and r['synthetic']['CONFLICT']['cross_pair_gain_bits']<0 and abs(r['synthetic']['NULL']['cross_pair_gain_bits'])<1e-9;cost=r['costs'];assert cost['coefficient_payload_bytes']==822*2*8 and cost['partition_payload_bytes']==sum(parts[n].nbytes for n in parts.files) and cost['partition_archive_bytes']==(H/'PARTITIONS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(p.nbytes for p in probs.values()) and cost['reused_archive_file_bytes']==(oldpath/'PROBABILITIES.npz').stat().st_size;assert len(witnesses)==6;out=dict(status='PASS',Unicode_jamo_tuple_native_partition_equivalence_all11172=True,all_137_pair_partitions_disjoint=True,all_822_laws_1644_Newton_fit_gain_KKT_support=True,Counter_PRE_all_queries_and_six_tables=True,synthetic_positive_null_conflict=True,held_label_isolation_witnesses=witnesses,summary_criteria_costs_original_hashes=True,max_probability_error=maxprob,max_coefficient_error=maxcoef,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
