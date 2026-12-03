import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,itertools,json,math,statistics,copy
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b64_reference',R/'_glim_one_predicate_domains_b64_20261003/audit.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base);o=base.o;ref=base.ref
s=importlib.util.spec_from_file_location('b65_trial',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
PARENTS=('BASE','RECENT','PAIR');RADIX=1<<21

def close(a,b,tol=1e-7):assert abs(a-b)<tol,(a,b)
def pool_reference(G,H,N):
    allrows=list(range(len(G)));gs=base.fit(G,H,N,allrows);pool=[dict(mask=-1,leaf_G=[gs[0]],leaf_H=[gs[1]],leaf_N=[gs[2]],w=[gs[3]],Q=gs[4])]
    for count in range(2,max(len(G)-1,2)):
        for right in itertools.combinations(range(1,len(G)),count):
            left=[i for i in allrows if i not in right];stats=[base.fit(G,H,N,rows) for rows in (left,list(right))]
            if len(left)<2 or any(min(x[2])<64 for x in stats):continue
            mask=sum(1<<(i-1) for i in right);pool.append(dict(mask=mask,leaf_G=[s[0] for s in stats],leaf_H=[s[1] for s in stats],leaf_N=[s[2] for s in stats],w=[s[3] for s in stats],Q=math.fsum(s[4] for s in stats)))
    return sorted(pool,key=lambda x:x['mask'])

def choose(pool,penalty):
    score=lambda x:x['Q']-(penalty if x['mask']>=0 else 0.);best=max(pool,key=lambda x:(round(score(x),9),-x['mask']));return dict(**best,penalty_nats=penalty,score=score(best),rounded_score=round(score(best),9))

def check_model(refmodel,saved):
    assert refmodel['mask']==saved['mask'] and refmodel['leaf_N']==saved['leaf_N']
    for k in ('leaf_G','leaf_H','w'):assert np.max(np.abs(np.asarray(refmodel[k])-np.asarray(saved[k])))<1e-7
    for k in ('Q','penalty_nats','score','rounded_score'):
        if k in refmodel:close(refmodel[k],saved[k])
    for g,h,w in zip(saved['leaf_G'],saved['leaf_H'],saved['w']):
        for src in range(2):
            d=g[src]-(h[src]+.5)*w[src];assert -1<=w[src]<=1;assert abs(d)<1e-7 if -1<w[src]<1 else d>=-1e-7 if w[src]==1 else d<=1e-7

def real_gain(b,z,t,phi,gi,model):
    side=np.asarray([0 if model['mask']<0 or j==0 else (model['mask']>>(int(j)-1))&1 for j in gi],dtype=int);v=np.asarray(model['w'])[side,(phi>0).astype(int)];exp=np.exp(v);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((H/'RESULT.json').read_text());models=json.loads((H/'MODELS.json').read_text());b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003';old=json.loads((b63/'RESULT.json').read_text());b64r=json.loads((b64/'RESULT.json').read_text());b64lookup={(e['parent'],e['index']):e for e in b64r['entries']}
    for key,p in (('original_B63_result_sha256',b63/'RESULT.json'),('original_B63_audit_sha256',b63/'AUDIT.json'),('original_B64_result_sha256',b64/'RESULT.json'),('original_B64_audit_sha256',b64/'AUDIT.json'),('models_sha256',H/'MODELS.json'),('read_checks_sha256',H/'READ_CHECKS.npz')):assert r[key]==o.sha(p)
    assert r['original_B63_result_sha256']==json.loads((b63/'AUDIT.json').read_text())['result_sha256'] and r['original_B64_result_sha256']==json.loads((b64/'AUDIT.json').read_text())['result_sha256'];data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];input=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input['programs'][0]['entries'] if e['support']['eligible']];evs={e['index']:e for e in ref.ref.make_events(data,ta,eligible)};docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);features=np.load(b64/'FEATURES.npz',allow_pickle=False);arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];lookup={(e['parent'],e['index']):e for e in r['entries']};totalcandidates=0;maxpool=0;witnesses=[];tested=set()
    for original,trainmodel in zip(old['entries'],models):
        row=lookup[original['parent'],original['index']];e=evs[original['index']];k=e['program']['field'];assert row['program']==trainmodel['program']==original['program'] and row['N']==trainmodel['N']==original['N'];frames=np.asarray([x['frame'] for x in original['pair_states'][0]],dtype=np.uint64);group=parts['frame_'+str(k)][(e['first']-0xac00).astype(int)];allowed=np.isin(group,frames);fold=np.asarray([docmap[int(d)] for d in data['doc'][e['rows']]]);aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);assert np.array_equal(q[aa],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']) and np.array_equal(q[bb],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);p,z_=arc['PRE_'+original['parent']][aa],arc['PRE_'+original['parent']][bb];b,z=p/(p+z_),z_/(p+z_);control=b64lookup[original['parent'],original['index']]
        for j in (0,1):
            states=original['pair_states'][j];G=np.asarray([x['G'] for x in states]).reshape(-1,2);H_=np.asarray([x['H'] for x in states]).reshape(-1,2);N=np.asarray([x['N'] for x in states],dtype=int).reshape(-1,2);pool=pool_reference(G,H_,N);totalcandidates+=len(pool);maxpool=max(maxpool,len(pool));saved=trainmodel['folds'][j];scored=row['folds'][j];assert saved['frames']==frames.astype(int).tolist() and saved['feasible_partitions']==len(pool)-1;assert saved['candidates']==scored['candidates'] and len(saved['candidates'])==len(pool)
            for a,bc in zip(pool,saved['candidates']):assert a['mask']==bc['mask'];close(a['Q'],bc['Q'])
            for mode,penalty in (('TRAIN_MATCHED',control['models']['TRUE'][j]['search_penalty_nats']),('TRAIN_ACCOUNTED',math.log(len(pool)))):
                expected=choose(pool,penalty);check_model(expected,saved[mode]);check_model(expected,scored[mode])
            true=control['models']['TRUE'][j];close(saved['TRUE_training_Q'],true['Q']);close(saved['TRUE_training_penalty'],true['search_penalty_nats']);assert max(x['Q'] for x in pool)>=true['Q']-1e-7
            frame0=parts['frame_'+str(k)];reps=[int(np.flatnonzero(frame0==fr)[0]) for fr in frames];matrix=features[str(k)+'_TRUE'][reps];bymask={x['mask']:x for x in pool}
            for c in true['candidate_training']:
                bits=matrix[:,c['feature']]^c['invert'];mask=sum(int(bits[i])<<(i-1) for i in range(1,len(frames)));assert mask in bymask;close(bymask[mask]['Q'],c['Q'])
            use=allowed&(fold!=j);gi=np.searchsorted(frames,group[use]);assert scored['held_N']==int(use.sum());maxreference=-math.inf
            for candidate,score in zip(pool,scored['candidate_held_scores']):
                assert candidate['mask']==score['mask'];g=real_gain(b[use],z[use],e['t'][use],e['phi'][use],gi,candidate);close(g,score['held_gain_bits']);maxreference=max(maxreference,g)
            best=max(scored['candidate_held_scores'],key=lambda x:(x['held_gain_bits'],-x['mask']));assert best['mask']==scored['ORACLE_SELECTION']['mask'];check_model(bymask[best['mask']],scored['ORACLE_SELECTION']);close(best['held_gain_bits'],scored['ORACLE_SELECTION']['held_gain_bits']);assert scored['ORACLE_SELECTION']['held_gain_bits']>=maxreference-1e-7 and scored['ORACLE_SELECTION']['held_gain_bits']>=control['held_folds'][j]['TRUE']-1e-7;close(scored['TRUE_held_gain_bits'],control['held_folds'][j]['TRUE'],1e-12)
            for mode in ('TRAIN_MATCHED','TRAIN_ACCOUNTED'):close(scored[mode]['held_gain_bits'],next(s['held_gain_bits'] for s in scored['candidate_held_scores'] if s['mask']==scored[mode]['mask']))
            if original['parent']=='RECENT' and original['support_eligible'] and j==0 and len(tested)<4 and original['index'] not in tested:
                tested.add(original['index']);tnew=1-e['t'];heldG=[math.fsum(float(z[i]) if tnew[i] else -float(b[i]) for i in np.flatnonzero((group==fr)&(fold==1)&(e['phi']==src))) for fr in frames for src in (-1,1)];assert len(heldG)==len(frames)*2;changed=copy.deepcopy(original['pair_states'])
                for i,state in enumerate(changed[1]):state['G']=heldG[2*i:2*i+2]
                penalties=[x['search_penalty_nats'] for x in control['models']['TRUE']];before=trial.compile_states(original['pair_states'],penalties);after=trial.compile_states(changed,penalties);assert before[0]==after[0]
                witnesses.append(original['index'])
        for mode in ('TRAIN_MATCHED','TRAIN_ACCOUNTED','ORACLE_SELECTION'):close(row['gains'][mode],math.fsum(f[mode]['held_gain_bits'] for f in row['folds']))
        close(row['reference_TRUE_gain_bits'],control['gains']['TRUE'],1e-12);close(row['reference_PRIVATE_gain_bits'],original['gains']['PRIVATE_BOTH'],1e-12)
    assert len(models)==len(r['entries'])==len(lookup)==411
    for par in PARENTS:
        es=[e for e in r['entries'] if e['parent']==par and e['support_eligible']];d=r['summaries'][par];assert d['supported_laws']==len(es)==44
        for mode in ('TRAIN_MATCHED','TRAIN_ACCOUNTED','ORACLE_SELECTION'):
            close(d['median_'+mode+'_gain_per_event'],statistics.median(e['gains'][mode]/e['N'] for e in es),1e-12);close(d['median_'+mode+'_minus_TRUE_per_event'],statistics.median((e['gains'][mode]-e['reference_TRUE_gain_bits'])/e['N'] for e in es),1e-12);close(d['median_'+mode+'_minus_PRIVATE_per_event'],statistics.median((e['gains'][mode]-e['reference_PRIVATE_gain_bits'])/e['N'] for e in es),1e-12);assert d[mode+'_split_docmodels']==sum(x[mode]['mask']>=0 for e in es for x in e['folds'])
    positive=r['summaries']['RECENT']['median_TRAIN_MATCHED_minus_TRUE_per_event']>0;assert r['criteria']==dict(TRAIN_MATCHED_above_TRUE=positive) and r['status']==('LIMITED_TWO_GROUP_EXPRESSIVITY' if positive else 'NO_TRAIN_EXPRESSIVITY_GAIN_IN_SCOPE');sy=r['synthetic'];G=np.asarray([[120,120],[-120,-120],[-120,-120],[120,120]],dtype=float);H_=np.full((4,2),250.);N=np.full((4,2),1000);matrix=np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);restricted=base.learn(G,H_,N,matrix);base.check_model(restricted,sy['restricted']);check_model(choose(pool_reference(G,H_,N),restricted['search_penalty_nats']),sy['TRAIN_MATCHED']);check_model(choose(pool_reference(np.zeros_like(G),H_,N),restricted['search_penalty_nats']),sy['NULL']);assert sy['restricted']['feature']==-1 and sy['TRAIN_MATCHED']['mask']==3 and sy['NULL']['mask']==-1
    for name,targetnull,key in (('TRAIN_MATCHED',False,'matched_held_gain_bits'),('NULL',True,'null_held_gain_bits')):
        model=sy[name];vals=[]
        for i in range(4):
            leaf=0 if model['mask']<0 or i==0 else (model['mask']>>(i-1))&1;count=500 if targetnull else 620 if i in (0,3) else 380
            for w in model['w'][leaf]:den=.5*math.exp(w)+.5;vals.append(count*math.log2(math.exp(w)/den)+(1000-count)*math.log2(1/den))
        close(math.fsum(vals),sy[key]);assert sy[key]>0 if not targetnull else abs(sy[key])<1e-9
    read=np.load(H/'READ_CHECKS.npz',allow_pickle=False);offset=np.arange(11172);p=np.arange(1,11175,dtype=float);p/=p.sum();oldmap={(e['parent'],e['index']):e for e in old['entries']};maxdense=0.
    for check in r['checks']:
        row=lookup['RECENT',check['index']];original=oldmap['RECENT',check['index']];k=check['program']['field'];stride=(588,28,1)[k];size=(19,21,28)[k];first=np.flatnonzero(offset//stride%size==check['program']['a']);second=first+(check['program']['b']-check['program']['a'])*stride;frames=row['folds'][0]['frames'];index={f:i for i,f in enumerate(frames)};model=row['folds'][0][check['mode']];v=[]
        for fr in parts['frame_'+str(k)][first]:
            i=index.get(int(fr));side=0 if model['mask']<0 or i is None or i==0 else (model['mask']>>(i-1))&1;w=original['folds'][0]['w'] if i is None else model['w'][side];v.append(w[0] if check['phi']<0 else w[1])
        exp=np.exp(v);mass=p[first]+p[second];den=p[first]*exp+p[second];out=p.copy();out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-read[check['key']])));maxdense=max(maxdense,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0) and np.array_equal(out[-2:],p[-2:])
    cost=r['costs'];coeff=sum(2*len(x[m]['w']) for e in models for x in e['folds'] for m in ('TRAIN_MATCHED','TRAIN_ACCOUNTED'));keys=sum(len(x['frames']) for e in models for x in e['folds']);assert cost['total_scored_candidate_fold_models']==totalcandidates and cost['max_candidate_pool']==maxpool and cost['TRAIN_band_coefficient_count']==coeff and cost['TRAIN_coefficient_payload_bytes']==coeff*8 and cost['pair_frame_identity_payload_bytes']==keys*8 and cost['models_diagnostic_file_bytes']==(H/'MODELS.json').stat().st_size and cost['read_diagnostic_archive_bytes']==(H/'READ_CHECKS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(arc['PRE_'+p].nbytes for p in PARENTS);assert len(witnesses)==4 and len(r['checks'])==12;out=dict(status='PASS',all411_exhaustive_combinations_pool_coverage_TRUE=True,allTRAIN_Q_KKT_rank_penalty_models=True,all_candidate_held_gains_Oracle_selection=True,frozen_B63_B64_audited_ancestors_reused=True,TRAIN_isolation_witnesses=witnesses,all12_dense_legal_Read=True,synthetic_checkerboard_NULL=True,summary_criteria_storage_hashes=True,max_dense_error=maxdense,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
