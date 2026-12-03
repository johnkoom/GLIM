import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,statistics,struct,copy
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b63_reference',R/'_glim_nested_source_credit_b63_20261003/audit.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base);o=base.o;ref=base.ref
s=importlib.util.spec_from_file_location('b64_trial',H/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
FAMILIES=('TRUE','SHUFFLE','JAMO_BIN','JAMO_OH');PARENTS=('BASE','RECENT','PAIR');RADIX=1<<21

def close(a,b,tol=1e-7):assert abs(a-b)<tol,(a,b)
def fit(G,H,N,rows):
    g=[math.fsum(float(G[i,s]) for i in rows) for s in range(2)];h=[math.fsum(float(H[i,s]) for i in rows) for s in range(2)];n=[sum(int(N[i,s]) for i in rows) for s in range(2)];w=[max(-1.,min(1.,g[s]/(h[s]+.5))) for s in range(2)];q=math.fsum(g[s]*w[s]-.5*(h[s]+.5)*w[s]**2 for s in range(2));return g,h,n,w,q

def learn(G,H,N,values):
    stats=fit(G,H,N,list(range(len(G))));base=dict(feature=-1,invert=0,leaf_G=[stats[0]],leaf_H=[stats[1]],leaf_N=[stats[2]],w=[stats[3]],Q=stats[4]);pool=[];signatures=set()
    for j in range(values.shape[1]):
        invert=int(values[0,j]) if len(values) else 0;pattern=[int(v)^invert for v in values[:,j]];signature=tuple(pattern)
        if signature in signatures:continue
        signatures.add(signature);parts=[[i for i,x in enumerate(pattern) if x==side] for side in (0,1)]
        if any(len(rows)<2 for rows in parts):continue
        stat=[fit(G,H,N,rows) for rows in parts]
        if any(min(x[2])<64 for x in stat):continue
        pool.append(dict(feature=j,invert=invert,leaf_G=[x[0] for x in stat],leaf_H=[x[1] for x in stat],leaf_N=[x[2] for x in stat],w=[x[3] for x in stat],Q=math.fsum(x[4] for x in stat)))
    penalty=math.log(len(pool)+1);base.update(score=base['Q'],rounded_score=round(base['Q'],9))
    for x in pool:x.update(score=x['Q']-penalty,rounded_score=round(x['Q']-penalty,9))
    best=max([base]+pool,key=lambda x:(x['rounded_score'],-x['feature']));return dict(**best,feasible_partitions=len(pool),search_penalty_nats=penalty,baseline_Q=base['Q'],candidate_training=[dict(feature=x['feature'],invert=x['invert'],Q=x['Q'],rounded_score=x['rounded_score']) for x in pool])

def check_model(expected,saved):
    for key in ('feature','invert','feasible_partitions','leaf_N'):assert expected[key]==saved[key],key
    for key in ('Q','score','rounded_score','search_penalty_nats','baseline_Q'):close(expected[key],saved[key])
    for key in ('leaf_G','leaf_H','w'):assert np.max(np.abs(np.asarray(expected[key])-np.asarray(saved[key])))<1e-7
    assert len(expected['candidate_training'])==len(saved['candidate_training'])
    for a,b in zip(expected['candidate_training'],saved['candidate_training']):assert a['feature']==b['feature'] and a['invert']==b['invert'];close(a['Q'],b['Q']);close(a['rounded_score'],b['rounded_score'])
    for g,h,w in zip(saved['leaf_G'],saved['leaf_H'],saved['w']):
        for s in range(2):
            d=g[s]-(h[s]+.5)*w[s];assert -1<=w[s]<=1;assert abs(d)<1e-7 if -1<w[s]<1 else d>=-1e-7 if w[s]==1 else d<=1e-7

def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((H/'RESULT.json').read_text());models=json.loads((H/'MODELS.json').read_text());b63=R/'_glim_nested_source_credit_b63_20261003';old=json.loads((b63/'RESULT.json').read_text());assert r['original_B63_result_sha256']==o.sha(b63/'RESULT.json')==json.loads((b63/'AUDIT.json').read_text())['result_sha256'] and r['original_B63_audit_sha256']==o.sha(b63/'AUDIT.json')
    for key,name in (('models_sha256','MODELS.json'),('packet_sha256','DEPLOYMENT.bin'),('features_sha256','FEATURES.npz'),('descriptor_sha256','FEATURE_DESCRIPTOR.json'),('read_checks_sha256','READ_CHECKS.npz')):assert r[key]==o.sha(H/name)
    desc=json.loads((H/'FEATURE_DESCRIPTOR.json').read_text());rng=np.random.default_rng(6401);perms=[rng.permutation(n).tolist() for n in (19,21,28)];assert desc['seed']==6401 and desc['permutations']==perms;glyph=np.arange(11172);roles=(glyph//588,glyph//28%21,glyph%28);encoder=trial.prev.c.old.old.encode_syllable;book=np.asarray([int(encoder(chr(0xac00+int(i))),2) for i in glyph],dtype=np.uint64);mapped=np.asarray(perms[0])[roles[0]]*588+np.asarray(perms[1])[roles[1]]*28+np.asarray(perms[2])[roles[2]];savedfeatures=np.load(H/'FEATURES.npz',allow_pickle=False);features={};expecteddesc={}
    for k in range(3):
        for family in FAMILIES:
            labels=[]
            if family in ('TRUE','SHUFFLE'):
                for j,(lo,hi) in enumerate(((37,58),(23,37),(0,23))):
                    if j!=k:labels.extend(dict(type='BIT',bit=b) for b in range(lo,hi))
            else:
                for j,size in enumerate((19,21,28)):
                    if j!=k:labels.extend(dict(type=family,role=j,value=v) for v in range(5 if family=='JAMO_BIN' else size))
            key=str(k)+'_'+family;expecteddesc[key]=labels;columns=[]
            for d in labels:
                if d['type']=='BIT':columns.append(((book if family=='TRUE' else book[mapped])//np.uint64(1<<d['bit'])%np.uint64(2)).astype(np.int8))
                else:columns.append(((roles[d['role']]//(1<<d['value']))%2).astype(np.int8) if d['type']=='JAMO_BIN' else (roles[d['role']]==d['value']).astype(np.int8))
            expected=np.stack(columns,axis=1);assert np.array_equal(expected,savedfeatures[key]);cube=expected.reshape(19,21,28,len(labels));assert np.array_equal(cube.min(axis=k),cube.max(axis=k));features[key]=expected
    assert desc['features']==expecteddesc and set(savedfeatures.files)==set(features);parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);rep={}
    for k in range(3):
        frame,ix=np.unique(parts['frame_'+str(k)],return_index=True);rep[k]=dict(zip(map(int,frame),map(int,ix)))
    packet=(H/'DEPLOYMENT.bin').read_bytes();cursor=0;totalmodels=0
    for e,original in zip(models,old['entries']):
        assert e['index']==original['index'] and e['program']==original['program'] and e['parent']==original['parent'] and e['N']==original['N'] and e['support_eligible']==original['support_eligible'];frames=[x['frame'] for x in original['pair_states'][0]];indices=[rep[e['program']['field']][f] for f in frames]
        for family in FAMILIES:
            values=features[str(e['program']['field'])+'_'+family][indices]
            for j in (0,1):
                states=original['pair_states'][j];G=np.asarray([x['G'] for x in states]).reshape(-1,2);H_=np.asarray([x['H'] for x in states]).reshape(-1,2);N=np.asarray([x['N'] for x in states],dtype=int).reshape(-1,2);expected=learn(G,H_,N,values);m=e['models'][family][j];check_model(expected,m);header=struct.unpack_from('<HBBBBBB',packet,cursor);cursor+=8;assert header==(e['index'],PARENTS.index(e['parent']),j,FAMILIES.index(family),m['feature'] if m['feature']>=0 else 255,m['invert'],len(m['w']));w=np.frombuffer(packet,dtype='<f8',count=2*len(m['w']),offset=cursor).reshape(-1,2);cursor+=w.nbytes;assert np.array_equal(w,np.asarray(m['w']));totalmodels+=1
    assert len(models)==len(r['entries'])==411 and totalmodels==3288 and cursor==len(packet);data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert [len(tr),len(ta)]==[r['fit_whole'],r['fit_active']];source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];evs={e['index']:e for e in ref.ref.make_events(data,ta,eligible)};support=json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/SUPPORT.json').read_text());sup={e['index']:e for e in support};docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];lookup={(e['parent'],e['index']):e for e in r['entries']};witnesses=[];seen=False
    for original,saved in zip(old['entries'],models):
        row=lookup[original['parent'],original['index']];assert all(row[key]==saved[key] for key in saved);e=evs[original['index']];k=e['program']['field'];glyph=(e['first']-0xac00).astype(int);group=parts['frame_'+str(k)][glyph];frames=[g['frame'] for g in sup[e['index']]['groups'] if g['eligible']];allowed=np.isin(group,frames);fold=np.asarray([docmap[int(d)] for d in data['doc'][e['rows']]]);aa=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']);bb=np.searchsorted(q,e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);assert np.array_equal(q[aa],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['first']) and np.array_equal(q[bb],e['rows'].astype(np.uint64)*np.uint64(RADIX)+e['second']);p,z_=arc['PRE_'+original['parent']][aa],arc['PRE_'+original['parent']][bb];b,z=p/(p+z_),z_/(p+z_);scores=[]
        for j in (0,1):
            use=allowed&(fold!=j);fs={}
            for family in FAMILIES:
                model=saved['models'][family][j];leaf=np.zeros(int(use.sum()),dtype=int) if model['feature']<0 else features[str(k)+'_'+family][glyph[use],model['feature']]^model['invert'];w=np.asarray(model['w']);theta=w[leaf,(e['phi'][use]>0).astype(int)];exp=np.exp(theta);den=z[use]+b[use]*exp;fs[family]=math.fsum(map(float,np.log2(np.where(e['t'][use],exp/den,1/den))));close(fs[family],row['held_folds'][j][family])
                actualleaf=trial.leaf_read(model,family,k,glyph[use],book,perms,expecteddesc);assert np.array_equal(actualleaf,leaf)
            scores.append(fs)
        for family in FAMILIES:close(math.fsum(x[family] for x in scores),row['gains'][family])
        close(row['reference_SHARED_BOTH_gain_bits'],original['gains']['SHARED_BOTH'],1e-12);close(row['reference_PRIVATE_BOTH_gain_bits'],original['gains']['PRIVATE_BOTH'],1e-12)
        if not seen and original['parent']=='RECENT' and original['support_eligible']:
            seen=True;changed=copy.deepcopy(original['pair_states']);tnew=1-e['t']
            for state in changed[1]:
                state['G']=[math.fsum(float(z[i]) if tnew[i] else -float(b[i]) for i in np.flatnonzero((group==state['frame'])&(fold==1)&(e['phi']==src))) for src in (-1,1)]
            indices=[rep[k][f] for f in frames]
            for family in FAMILIES:
                values=features[str(k)+'_'+family][indices];before=trial.compile_states(original['pair_states'],values);after=trial.compile_states(changed,values);assert before[0]==after[0];witnesses.append(family)
    for par in PARENTS:
        es=[e for e in r['entries'] if e['parent']==par and e['support_eligible']];summ=r['summaries'][par];assert len(es)==summ['supported_laws']==44
        for family in FAMILIES:
            d=summ['families'][family];close(d['median_gain_per_event'],statistics.median(e['gains'][family]/e['N'] for e in es),1e-12);close(d['median_minus_SHARED_per_event'],statistics.median((e['gains'][family]-e['reference_SHARED_BOTH_gain_bits'])/e['N'] for e in es),1e-12);assert d['split_docmodels']==sum(m['feature']>=0 for e in es for m in e['models'][family]) and d['band_coefficient_count']==sum(2*len(m['w']) for e in es for m in e['models'][family])
        for family in FAMILIES[1:]:close(summ['TRUE_minus_controls'][family],statistics.median((e['gains']['TRUE']-e['gains'][family])/e['N'] for e in es),1e-12)
        close(summ['median_TRUE_minus_PRIVATE_BOTH_per_event'],statistics.median((e['gains']['TRUE']-e['reference_PRIVATE_BOTH_gain_bits'])/e['N'] for e in es),1e-12)
    d=r['summaries']['RECENT']['families']['TRUE'];a=d['median_gain_per_event']>0;b=d['median_minus_SHARED_per_event']>0;assert r['criteria']==dict(TRUE_positive=a,TRUE_above_SHARED=b) and r['status']==('LIMITED_ONE_PREDICATE_SHARING' if a and b else 'NO_GAIN_IN_ONE_PREDICATE_SCOPE');G=np.asarray([[120,120],[120,120],[-120,-120],[-120,-120]],dtype=float);H_=np.full((4,2),250.);N=np.full((4,2),1000);values=np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);check_model(learn(G,H_,N,values),r['synthetic']['POSITIVE']);check_model(learn(np.zeros_like(G),H_,N,values),r['synthetic']['NULL']);assert r['synthetic']['POSITIVE']['feature']==0 and r['synthetic']['NULL']['feature']==-1
    for name in ('POSITIVE','NULL'):
        model=r['synthetic'][name];scores=[]
        for groupindex in range(4):
            leaf=0 if model['feature']<0 else int(values[groupindex,model['feature']])^model['invert'];count=500 if name=='NULL' else 620 if groupindex<2 else 380
            for src in range(2):
                v=model['w'][leaf][src];den=.5*math.exp(v)+.5;scores.append(count*math.log2(math.exp(v)/den)+(1000-count)*math.log2(1/den))
        close(math.fsum(scores),model['held_gain_bits'])
    assert r['synthetic']['POSITIVE']['held_gain_bits']>0 and abs(r['synthetic']['NULL']['held_gain_bits'])<1e-9
    read=np.load(H/'READ_CHECKS.npz',allow_pickle=False);p=np.arange(1,11175,dtype=float);p/=p.sum();offset=np.arange(11172);maxdense=0.
    for check in r['checks']:
        row=lookup['RECENT',check['index']];k=check['program']['field'];assert row['program']==check['program'];stride=(588,28,1)[k];size=(19,21,28)[k];first=np.flatnonzero(offset//stride%size==check['program']['a']);second=first+(check['program']['b']-check['program']['a'])*stride;model=row['models'][check['family']][0];leaf=np.zeros(len(first),dtype=int) if model['feature']<0 else features[str(k)+'_'+check['family']][first,model['feature']]^model['invert'];w=np.asarray(model['w'])[leaf];theta=(w[:,0]+w[:,1])/2+check['phi']*(w[:,1]-w[:,0])/2;exp=np.exp(theta);mass=p[first]+p[second];den=p[first]*exp+p[second];out=p.copy();out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-read[check['key']])));maxdense=max(maxdense,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0) and np.array_equal(out[-2:],p[-2:]) and np.max(np.abs(out[first]+out[second]-mass))<1e-15;assert np.array_equal(leaf,trial.leaf_read(model,check['family'],k,first,book,perms,expecteddesc))
    cost=r['costs'];count=sum(2*len(m['w']) for e in models for fs in e['models'].values() for m in fs);assert cost['canonical_codebook_payload_bytes']==book.nbytes and cost['role_permutation_payload_bytes']==sum(len(p) for p in perms) and cost['band_coefficient_count']==count and cost['coefficient_payload_bytes']==count*8 and cost['compact_packet_bytes']==len(packet) and cost['feature_payload_bytes']==sum(v.nbytes for v in features.values()) and cost['feature_archive_bytes']==(H/'FEATURES.npz').stat().st_size and cost['feature_descriptor_bytes']==(H/'FEATURE_DESCRIPTOR.json').stat().st_size and cost['models_diagnostic_file_bytes']==(H/'MODELS.json').stat().st_size and cost['read_diagnostic_archive_bytes']==(H/'READ_CHECKS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(arc['PRE_'+p].nbytes for p in PARENTS) and cost['reused_parent_archive_file_bytes']==(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz').stat().st_size;assert len(witnesses)==4 and len(r['checks'])==18;out=dict(status='PASS',all12_feature_matrices_and11172_invariance=True,all3288_training_model_choices_dedup_Q_KKT=True,all3288_compact_packets_no_pair_guard=True,all411_raw_Unicode_held_gains_frozen_parent_archive=True,B63_audited_parent_and_GHN_hashes_reused=True,held_label_isolation_families=witnesses,all18_dense_legal_direct_bit_Read=True,synthetic_positive_NULL=True,summary_criteria_storage_hashes=True,max_dense_error=maxdense,result_sha256=o.sha(H/'RESULT.json'));(H/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
if __name__=='__main__':main()
