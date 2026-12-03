import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,statistics
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b59_reference',R/'_glim_joint_field_graph_b59_20261002/audit.py');ref=importlib.util.module_from_spec(s);s.loader.exec_module(ref);o=ref.o
s=importlib.util.spec_from_file_location('b62_trial',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
RADIX=1<<21;PARENTS=('BASE','RECENT','PAIR')

def close(a,b,tol=1e-6):assert abs(a-b)<tol,(a,b)
def gain(b,z,t,f,v):
    exp=np.exp(f*v);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def reference(b,z,t,f,group,fold,frames,saved):
    total={x:0. for x in ('PRIVATE','SHARED','ROTATE')};maxerr=0.;allowed=np.isin(group,frames)
    for k in (0,1):
        state=[];GG=[];HH=[];values=[];N=0
        for j,g in enumerate(frames):
            use=(group==g)&(fold==k);ii=np.flatnonzero(use);G=math.fsum(float(f[i])*(float(z[i]) if t[i] else -float(b[i])) for i in ii);H_=math.fsum(float(f[i])**2*float(b[i])*float(z[i]) for i in ii);n=len(ii);v=max(-1.,min(1.,G/(H_+1)));row=saved['pair_states'][k][j];assert row['frame']==g and row['N']==n
            for name,value in (('G',G),('H',H_),('v',v)):close(row[name],value);maxerr=max(maxerr,abs(row[name]-value))
            # Fixed-parent Credit statistics compose by adding disjoint event chunks.
            even=ii[::2];odd=ii[1::2];compose=math.fsum(float(f[i])*(float(z[i]) if t[i] else -float(b[i])) for i in even)+math.fsum(float(f[i])*(float(z[i]) if t[i] else -float(b[i])) for i in odd);close(compose,G,1e-9);composedH=math.fsum(float(f[i])**2*float(b[i])*float(z[i]) for i in even)+math.fsum(float(f[i])**2*float(b[i])*float(z[i]) for i in odd);close(composedH,H_,1e-9);assert len(even)+len(odd)==n;GG.append(G);HH.append(H_);values.append(v);N+=n
        shared=max(-1.,min(1.,math.fsum(GG)/(math.fsum(HH)+1)));held=allowed&(fold!=k);idx=np.flatnonzero(held);lookup=dict(zip(frames,values));rotate=dict(zip(frames,values[-1:]+values[:-1]));vp=np.asarray([lookup[int(group[i])] for i in idx]);vr=np.asarray([rotate[int(group[i])] for i in idx]);scores={name:gain(b[held],z[held],t[held],f[held],v) for name,v in (('PRIVATE',vp),('SHARED',shared),('ROTATE',vr))};row=saved['folds'][k];assert row['train_fold']==k and row['held_fold']==1-k and row['train_N']==N and row['held_N']==len(idx);close(shared,row['shared_v'],1e-10)
        for name,value in scores.items():close(value,row['gain_bits'][name]);total[name]+=value
    assert saved['N']==int(allowed.sum())
    for name,value in total.items():close(value,saved['gains'][name])
    return maxerr

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(e['path']))==e['sha256'] for e in lock['files']);r=json.loads((H/'RESULT.json').read_text());supports=json.loads((H/'SUPPORT.json').read_text());assert r['support_sha256']==o.sha(H/'SUPPORT.json') and r['read_checks_sha256']==o.sha(H/'READ_CHECKS.npz');b58=R/'_glim_prequential_field_credit_b58_20261002';b61=R/'_glim_unseen_pair_transfer_b61_20261003'
    for n,p in (('original_B58_result_sha256',b58/'RESULT.json'),('original_B58_audit_sha256',b58/'AUDIT.json'),('original_B61_result_sha256',b61/'RESULT.json'),('original_B61_audit_sha256',b61/'AUDIT.json'),('native_partitions_sha256',b61/'PARTITIONS.npz'),('reused_probability_archive_sha256',b58/'PROBABILITIES.npz')):assert r[n]==o.sha(p)
    assert r['original_B58_result_sha256']==json.loads((b58/'AUDIT.json').read_text())['result_sha256'] and r['original_B61_result_sha256']==json.loads((b61/'AUDIT.json').read_text())['result_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];assert len(eligible)==137;tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];order=sorted(set(map(int,data['doc'][tr])));docmap={d:i%2 for i,d in enumerate(order)};assert {int(k):v for k,v in r['document_folds'].items()}==docmap and len(order)==51;parts=np.load(b61/'PARTITIONS.npz',allow_pickle=False);offset=np.arange(11172);roles=(offset//588,offset//28%21,offset%28);bridges={}
    for k in range(3):
        other=[j for j in range(3) if j!=k];ids=roles[other[0]]*(19,21,28)[other[1]]+roles[other[1]];frame=parts['frame_'+str(k)];bridge={}
        for i,g in enumerate(ids):
            if int(g) in bridge:assert bridge[int(g)]==int(frame[i])
            else:bridge[int(g)]=int(frame[i])
        assert len(set(bridge.values()))==len(bridge);bridges[k]=bridge
    evs=ref.ref.make_events(data,ta,eligible);q=ref.ref.make_query(data,tr,evs);arc=np.load(b58/'PROBABILITIES.npz',allow_pickle=False);assert np.array_equal(q,arc['query']);probs,tables=ref.replay(data,tr,q);parentarc=np.load(R/'_glim_joint_forks_b42_20261001/TABLES_INNER.npz',allow_pickle=False)
    for name,(ct,tot) in tables.items():o.verify_table(ct,parentarc,name)
    maxprob=0.
    for par in PARENTS:
        error=float(np.max(np.abs(probs[par]-arc['PRE_'+par])));assert error<1e-14;maxprob=max(maxprob,error)
    lookup={(e['parent'],e['kind'],e['index']):e for e in r['entries']};assert len(lookup)==len(r['entries'])==822;expected=[];witnesses=[];seen=set();maxstate=0.
    for e in evs:
        k=e['program']['field'];other=[j for j in range(3) if j!=k];off=(e['first']-0xac00).astype(int);ids=(off//(588,28,1)[other[0]]%(19,21,28)[other[0]])*(19,21,28)[other[1]]+off//(588,28,1)[other[1]]%(19,21,28)[other[1]];group=np.asarray([bridges[k][int(g)] for g in ids],dtype=np.uint64);docs=data['doc'][e['rows']];fold=np.asarray([docmap[int(d)] for d in docs]);groups=[]
        for g in sorted(set(map(int,group))):
            fs=[]
            for j in (0,1):
                ii=np.flatnonzero((group==g)&(fold==j));counter=Counter((int(e['phi'][i]),int(e['t'][i])) for i in ii);cells=[counter[src,target] for src in (-1,1) for target in (1,0)];fs.append(dict(fold=j,N=len(ii),docs=len(set(map(int,docs[ii]))),cells=cells))
            groups.append(dict(frame=g,folds=fs,eligible=all(x['N']>=64 and x['docs']>=2 and min(x['cells'])>=4 for x in fs)))
        frames=[g['frame'] for g in groups if g['eligible']];n=sum(x['N'] for g in groups if g['eligible'] for x in g['folds']);sup=dict(index=e['index'],program=e['program'],groups=groups,supported_pairs=len(frames),supported_N=n,eligible=len(frames)>=4 and n>=1024);expected.append(sup);aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second'])
        for par in PARENTS:
            p,z_=probs[par][aa],probs[par][bb];b,z=p/(p+z_),z_/(p+z_)
            for kind in ('ROOT','TRUE'):
                row=lookup[par,kind,e['index']];assert row['program']==e['program'] and row['support_eligible']==sup['eligible'];f=np.ones(len(e['t'])) if kind=='ROOT' else e['phi'];maxstate=max(maxstate,reference(b,z,e['t'],f,group,fold,frames,row));w=(kind,k)
                if par=='RECENT' and frames and w not in seen:
                    seen.add(w);changed=e['t'].copy();changed[fold==1]=1-changed[fold==1];before=trial.estimate(b,z,e['t'],f,group,fold,frames);after=trial.estimate(b,z,changed,f,group,fold,frames);assert before['pair_states'][0]==after['pair_states'][0] and before['folds'][0]['shared_v']==after['folds'][0]['shared_v'];witnesses.append(dict(kind=kind,field=k,index=e['index']))
    assert supports==expected
    for par in PARENTS:
        for kind in ('ROOT','TRUE'):
            es=[e for e in r['entries'] if e['parent']==par and e['kind']==kind and e['support_eligible']];d=r['summaries'][par][kind];assert d['supported_laws']==len(es) and d['supported_by_field']==[sum(e['program']['field']==k for e in es) for k in range(3)] and d['private_coefficient_count']==sum(2*len(e['pair_states'][0]) for e in es) and d['shared_coefficient_count']==2*len(es)
            if es:
                for name in ('PRIVATE','SHARED','ROTATE'):close(d['median_'+name+'_gain_per_event'],statistics.median([e['gains'][name]/e['N'] for e in es]),1e-12)
                for name in ('SHARED','ROTATE'):close(d['median_PRIVATE_minus_'+name+'_per_event'],statistics.median([(e['gains']['PRIVATE']-e['gains'][name])/e['N'] for e in es]),1e-12)
                assert d['PRIVATE_positive_laws']==sum(e['gains']['PRIVATE']>0 for e in es)
    d=r['summaries']['RECENT']['TRUE'];enough=d['supported_laws']>=16;a=enough and d['median_PRIVATE_gain_per_event']>0;b=enough and d['median_PRIVATE_minus_SHARED_per_event']>0;c=enough and d['median_PRIVATE_minus_ROTATE_per_event']>0;assert r['criteria']==dict(sufficient_support=enough,PRIVATE_positive=a,PRIVATE_above_SHARED=b,PRIVATE_above_ROTATE=c);assert r['status']==('INCONCLUSIVE_PAIR_DOCUMENT_SUPPORT' if not enough else 'LIMITED_PERSISTENT_PAIR_CREDIT' if a and b and c else 'NO_PERSISTENT_PAIR_GAIN_IN_SCOPE');n=1000;group=np.tile(np.repeat(np.arange(2),n),2).astype(np.uint64);fold=np.repeat(np.arange(2),2*n);phi=np.tile(np.where(np.arange(n)%2==0,1.,-1.),4);t=(phi>0).astype(float);t[group==1]=1-t[group==1];t[np.arange(4*n)%5==0]=1-t[np.arange(4*n)%5==0];base=other=np.full(4*n,.5)
    for name,target in (('HETEROGENEOUS',t),('NULL',(np.arange(4*n)%4<2).astype(float))):reference(base,other,target,phi,group,fold,[0,1],r['synthetic'][name])
    sy=r['synthetic']['HETEROGENEOUS']['gains'];assert sy['PRIVATE']>0 and sy['PRIVATE']>sy['SHARED'] and sy['PRIVATE']>sy['ROTATE'] and max(abs(v) for v in r['synthetic']['NULL']['gains'].values())<1e-9;checks=np.load(H/'READ_CHECKS.npz',allow_pickle=False);p=np.arange(1,11175,dtype=float);p/=p.sum();maxdense=0.
    for check in r['checks']:
        savedcase=lookup['RECENT',check['kind'],check['index']];assert check['program']==savedcase['program'] and check['frames']==[x['frame'] for x in savedcase['pair_states'][0]] and check['values']==[x['v'] for x in savedcase['pair_states'][0]]
        k=check['program']['field'];stride=(588,28,1)[k];size=(19,21,28)[k];a=check['program']['a'];b=check['program']['b'];first=np.flatnonzero(offset//stride%size==a);second=first+(b-a)*stride;out=p.copy();vals=dict(zip(check['frames'],check['values']));frame=parts['frame_'+str(k)];v=np.asarray([vals.get(int(frame[i]),0.) for i in first])*check['phi'];mass=p[first]+p[second];exp=np.exp(v);den=p[first]*exp+p[second];out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-checks[check['key']])));maxdense=max(maxdense,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0);close(float(np.max(np.abs(out[first]+out[second]-mass))),0,1e-15);assert np.array_equal(out[-2:],p[-2:])
    cost=r['costs'];count=sum(sum(len(xs) for xs in e['pair_states']) for e in r['entries']);assert cost['private_crossfold_coefficient_count']==count and cost['private_coefficient_payload_bytes']==count*8 and cost['private_GHN_payload_bytes']==count*24 and cost['shared_coefficient_payload_bytes']==822*2*8 and cost['native_partitions_payload_bytes']==sum(parts[k].nbytes for k in parts.files) and cost['support_file_bytes']==(H/'SUPPORT.json').stat().st_size and cost['read_diagnostic_archive_bytes']==(H/'READ_CHECKS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(p.nbytes for p in probs.values()) and cost['reused_archive_file_bytes']==(b58/'PROBABILITIES.npz').stat().st_size;assert len(witnesses)==6 and len(r['checks'])==18;out=dict(status='PASS',all137_Unicode_native_support_document_splits=True,all822_pair_states_coefficients_gains=True,Counter_PRE_all_queries_six_tables=True,synthetic_heterogeneous_NULL=True,fixed_parent_GHN_composition=True,held_label_isolation=witnesses,all18_dense_legal_distributions=True,summary_criteria_storage_hashes=True,max_probability_error=maxprob,max_state_error=maxstate,max_dense_error=maxdense,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
