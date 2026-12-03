import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json,math,statistics,struct,copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE.parent
s=importlib.util.spec_from_file_location('b64_reference',R/'_glim_one_predicate_domains_b64_20261003/audit.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
s=importlib.util.spec_from_file_location('b67_trial',HERE/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
o=base.o;FAMILIES=('TRUE','SHUFFLE','JAMO_BIN','JAMO_OH');PROTOCOLS=('CROSSED','REFINED');PARENTS=('BASE','RECENT','PAIR');RADIX=1<<21
def close(a,b,tol=1e-7):assert abs(a-b)<tol,(a,b)

CACHE={}

def context_statistics(case):
    assert np.array_equal(case['source'],(case['glyph']%28>0).astype(int)), 'Aggregation requires native coda source determined by c1 glyph'
    key=id(case)
    if key in CACHE:return CACHE[key][1]
    order=np.argsort(case['glyph'],kind='stable');glyphs,starts,counts=np.unique(case['glyph'][order],return_index=True,return_counts=True);pieces=np.split(order,starts[1:]);inverse=np.searchsorted(glyphs,case['glyph'])
    G=np.asarray([math.fsum(float(case['z'][i]) if case['t'][i] else -float(case['b'][i]) for i in rows) for rows in pieces]);H=np.asarray([math.fsum(float(case['b'][i]*case['z'][i]) for i in rows) for rows in pieces]);out=dict(glyphs=glyphs,first=order[starts],inverse=inverse,G=G,H=H,N=counts,source=(glyphs%28>0).astype(int));CACHE[key]=(case,out);return out

def fit(case,leaf,reachable,feature,invert):
    stats=context_statistics(case);group_leaf=leaf[stats['first']];assert np.array_equal(group_leaf[stats['inverse']],leaf)
    G=[];H=[];N=[];W=[];terms=[]
    for side in range(1 if feature<0 else 2):
        gs=[];hs=[];ns=[];ws=[]
        for src in range(2):
            use=(group_leaf==side)&(stats['source']==src);g=math.fsum(map(float,stats['G'][use]));hh=math.fsum(map(float,stats['H'][use]));n=int(stats['N'][use].sum());w=max(-1.,min(1.,g/(hh+.5)));gs.append(g);hs.append(hh);ns.append(n);ws.append(w);terms.append(g*w-.5*(hh+.5)*w*w)
        G.append(gs);H.append(hs);N.append(ns);W.append(ws)
    return dict(feature=feature,invert=invert,leaf_G=G,leaf_H=H,leaf_N=N,reachable=reachable.astype(int).tolist(),w=W,Q=math.fsum(terms))

def learn(case,values,protocol):
    source_all=np.arange(11172)%28>0;baseline=fit(case,np.zeros(len(case['t']),dtype=int),np.ones((1,2),dtype=bool),-1,0);pool=[];patterns=set();impossible=0
    for f in range(values.shape[1]):
        invert=int(values[case['glyph'][0],f]);whole=values[:,f]^invert;leaf=whole[case['glyph']];sig=tuple(map(int,leaf))
        if sig in patterns:continue
        patterns.add(sig);possible=np.asarray([[np.any((whole==side)&(source_all==bool(src))) for src in range(2)] for side in (0,1)]);m=fit(case,leaf,possible,f,invert);N=np.asarray(m['leaf_N'])
        if protocol=='CROSSED' and not possible.all():impossible+=1
        if any(len(set(map(int,case['frame'][leaf==side])))<2 or int(N[side].sum())<128 for side in (0,1)):continue
        if protocol=='CROSSED':
            if any(n<64 for row in m['leaf_N'] for n in row):continue
        else:
            assert not N[~possible].any()
            if any(N[side,src]<64 for side in (0,1) for src in (0,1) if possible[side,src]):continue
        pool.append(m)
    penalty=math.log(len(pool)+1);baseline.update(score=baseline['Q'],rounded_score=round(baseline['Q'],9))
    for m in pool:m.update(score=m['Q']-penalty,rounded_score=round(m['Q']-penalty,9))
    best=max([baseline]+pool,key=lambda m:(m['rounded_score'],-m['feature']));return dict(**best,search_penalty_nats=penalty,feasible_partitions=len(pool),rejected_structurally_impossible_crossed=impossible,baseline_Q=baseline['Q'],candidate_training=pool)

def check_fit(expected,saved):
    for key in ('feature','invert','leaf_N','reachable'):assert expected[key]==saved[key]
    for key in ('leaf_G','leaf_H','w'):assert np.max(np.abs(np.asarray(expected[key])-np.asarray(saved[key])))<1e-7
    for key in ('Q','score','rounded_score'):close(expected[key],saved[key])
    for g,h,w in zip(saved['leaf_G'],saved['leaf_H'],saved['w']):
        for src in range(2):
            d=g[src]-(h[src]+.5)*w[src];assert -1<=w[src]<=1;assert abs(d)<1e-7 if -1<w[src]<1 else d>=-1e-7 if w[src]==1 else d<=1e-7

def check_model(expected,saved):
    check_fit(expected,saved)
    for key in ('search_penalty_nats','baseline_Q'):close(expected[key],saved[key])
    for key in ('feasible_partitions','rejected_structurally_impossible_crossed'):assert expected[key]==saved[key]
    assert len(expected['candidate_training'])==len(saved['candidate_training'])
    for a,b in zip(expected['candidate_training'],saved['candidate_training']):check_fit(a,b)

def real_gain(b,z,t,v):
    exp=np.exp(v);den=z+b*exp;return math.fsum(map(float,np.log2(np.where(t,exp/den,1/den))))

def iter_models(path):
    decoder=json.JSONDecoder();buffer='';started=False
    with path.open(encoding='utf8') as stream:
        while True:
            buffer=buffer.lstrip()
            if not buffer:
                chunk=stream.read(1048576);assert chunk,'Truncated model array';buffer=chunk;continue
            if not started:
                assert buffer[0]=='[';buffer=buffer[1:];started=True;continue
            if buffer[0]==',':buffer=buffer[1:];continue
            if buffer[0]==']':assert not (buffer[1:]+stream.read()).strip();return
            try:value,end=decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk=stream.read(1048576);assert chunk,'Truncated model object';buffer+=chunk;continue
            yield value
            buffer=buffer[end:]

def main():
    continuation=json.loads((HERE/'AUDIT_CONTINUATION_PLAN.json').read_text());assert continuation['audit_script_sha256']==o.sha(Path(__file__)) and continuation['result_sha256']==o.sha(HERE/'RESULT.json')
    lock=json.loads((HERE/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((HERE/'RESULT.json').read_text());models=r['entries'];models_seen=0;b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003';original=json.loads((b63/'RESULT.json').read_text());reference=json.loads((b64/'RESULT.json').read_text());oldmap={(e['parent'],e['index']):e for e in original['entries']};refmap={(e['parent'],e['index']):e for e in reference['entries']};lookup={(e['parent'],e['index']):e for e in r['entries']}
    for label,path in (('B63',b63),('B64',b64)):
        assert r['original_'+label+'_result_sha256']==o.sha(path/'RESULT.json')==json.loads((path/'AUDIT.json').read_text())['result_sha256'];assert r['original_'+label+'_audit_sha256']==o.sha(path/'AUDIT.json')
    for key,name in (('models_sha256','MODELS.json'),('features_sha256','FEATURES.npz'),('descriptor_sha256','FEATURE_DESCRIPTOR.json'),('read_checks_sha256','READ_CHECKS.npz')):assert r[key]==o.sha(HERE/name)
    encoder=base.trial.prev.c.old.old.encode_syllable;glyph=np.arange(11172);book=np.asarray([int(encoder(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64);roles=(glyph//588,glyph//28%21,glyph%28);rng=np.random.default_rng(6401);perms=[rng.permutation(n).tolist() for n in (19,21,28)];mapped=np.asarray(perms[0])[roles[0]]*588+np.asarray(perms[1])[roles[1]]*28+np.asarray(perms[2])[roles[2]];desc=json.loads((HERE/'FEATURE_DESCRIPTOR.json').read_text());assert desc['seed']==6401 and desc['permutations']==perms;features=np.load(HERE/'FEATURES.npz',allow_pickle=False)
    for family in FAMILIES:
        labels=[];columns=[]
        if family in ('TRUE','SHUFFLE'):
            for bit in range(58):labels.append(dict(type='BIT',bit=bit));columns.append(((book if family=='TRUE' else book[mapped])//np.uint64(1<<bit)%np.uint64(2)).astype(np.int8))
        else:
            for role,size in enumerate((19,21,28)):
                for value in range(5 if family=='JAMO_BIN' else size):labels.append(dict(type=family,role=role,value=value));columns.append(((roles[role]//(1<<value))%2).astype(np.int8) if family=='JAMO_BIN' else (roles[role]==value).astype(np.int8))
        assert labels==desc['features'][family] and np.array_equal(np.stack(columns,axis=1),features[family])
    assert set(features.files)==set(FAMILIES);native_source=(book&np.uint64((1<<23)-1))!=0;assert np.array_equal(native_source,roles[2]>0)
    data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert (len(tr),len(ta))==(r['fit_whole'],r['fit_active']);input=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in input['programs'][0]['entries'] if e['support']['eligible']];events={e['index']:e for e in base.ref.ref.make_events(data,ta,eligible)};parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];packets={p:(HERE/('DEPLOYMENT_'+p+'.bin')).read_bytes() for p in PROTOCOLS};cursor={p:0 for p in PROTOCOLS};count=0;candidate_count=0;witnesses=[]
    for protocol in PROTOCOLS:assert r['packet_sha256'][protocol]==o.sha(HERE/('DEPLOYMENT_'+protocol+'.bin'))
    for saved in iter_models(HERE/'MODELS.json'):
        models_seen+=1;CACHE.clear()
        e=oldmap[saved['parent'],saved['index']];row=lookup[saved['parent'],saved['index']];assert e['support_eligible'] and all(row[key]==saved[key] for key in saved);event=events[e['index']];k=e['program']['field'];group=parts['frame_'+str(k)][(event['first']-0xac00).astype(int)];frames=[x['frame'] for x in e['pair_states'][0]];allowed=np.isin(group,frames);context=(data['c1'][event['rows']]-0xac00).astype(int);assert np.all((context>=0)&(context<11172));source=(context%28>0).astype(int);assert np.array_equal(source,(event['phi']>0).astype(int));fold=np.asarray([docmap[int(d)] for d in data['doc'][event['rows']]]);ak=event['rows'].astype(np.uint64)*np.uint64(RADIX)+event['first'];bk=event['rows'].astype(np.uint64)*np.uint64(RADIX)+event['second'];ai=np.searchsorted(q,ak);bi=np.searchsorted(q,bk);assert np.array_equal(q[ai],ak) and np.array_equal(q[bi],bk);p,z_=arc['PRE_'+e['parent']][ai],arc['PRE_'+e['parent']][bi];b,z=p/(p+z_),z_/(p+z_);cases=[]
        for j in (0,1):
            use=allowed&(fold==j);cases.append(dict(b=b[use],z=z[use],t=event['t'][use],source=source[use],frame=group[use],glyph=context[use]))
        for protocol in PROTOCOLS:
            for family in FAMILIES:
                for j in (0,1):
                    expected=learn(cases[j],features[family],protocol);m=saved['models'][protocol][family][j];check_model(expected,m);candidate_count+=len(m['candidate_training'])+1;close(m['baseline_Q'],e['folds'][j]['surrogate']['SHARED_BOTH'])
                    for key in ('G','H','N'):assert np.max(np.abs(np.asarray(m['leaf_'+key]).sum(axis=0)-np.asarray(e['folds'][j][key])))<1e-7
                    held=cases[1-j];leaf=np.zeros(len(held['t']),dtype=int) if m['feature']<0 else features[family][held['glyph'],m['feature']]^m['invert'];v=np.asarray(m['w'])[leaf,held['source']];close(real_gain(held['b'],held['z'],held['t'],v),row['held_folds'][j][protocol][family]);whole=np.zeros(11172,dtype=int) if m['feature']<0 else features[family][:,m['feature']]^m['invert'];assert np.array_equal(whole,trial.leaf_read(m,family,glyph,book,perms,desc['features']));possible=[[np.any((whole==side)&(native_source==bool(src))) for src in range(2)] for side in range(len(m['w']))];assert np.array_equal(possible,m['reachable'])
                    pos=cursor[protocol];header=struct.unpack_from('<HBBBBBB',packets[protocol],pos);pos+=8;assert header==(e['index'],PARENTS.index(e['parent']),j,FAMILIES.index(family),m['feature'] if m['feature']>=0 else 255,m['invert'],len(m['w']));weights=np.frombuffer(packets[protocol],dtype='<f8',count=2*len(m['w']),offset=pos).reshape(-1,2);pos+=weights.nbytes;cursor[protocol]=pos;assert np.array_equal(weights,m['w']);count+=1
        if e['parent']=='RECENT' and not witnesses:
            changed=copy.deepcopy(cases);changed[1]['t']=1-changed[1]['t']
            for family in FAMILIES:
                for protocol in PROTOCOLS:assert trial.compile_outer(cases,features[family],protocol)[0]==trial.compile_outer(changed,features[family],protocol)[0]
                witnesses.append(family)
        for protocol in PROTOCOLS:
            for family in FAMILIES:close(row['gains'][protocol][family],math.fsum(x[protocol][family] for x in row['held_folds']))
        close(row['reference_SHARED'],e['gains']['SHARED_BOTH'],1e-12);close(row['reference_PRIVATE'],e['gains']['PRIVATE_BOTH'],1e-12);close(row['reference_OUTPUT_TRUE'],refmap[e['parent'],e['index']]['gains']['TRUE'],1e-12)
    assert models_seen==len(models)==len(r['entries'])==len(lookup)==132 and count==2112 and len(witnesses)==4
    for protocol in PROTOCOLS:assert cursor[protocol]==len(packets[protocol])
    for parent in PARENTS:
        es=[e for e in r['entries'] if e['parent']==parent];d=r['summaries'][parent];assert d['supported_laws']==len(es)==44
        for family in FAMILIES:
            for protocol in PROTOCOLS:
                x=d['families'][family][protocol];close(x['median_gain_per_event'],statistics.median(e['gains'][protocol][family]/e['N'] for e in es),1e-12)
                for label,key in (('SHARED','reference_SHARED'),('OUTPUT_TRUE','reference_OUTPUT_TRUE'),('PRIVATE','reference_PRIVATE')):close(x['median_minus_'+label+'_per_event'],statistics.median((e['gains'][protocol][family]-e[key])/e['N'] for e in es),1e-12)
                assert x['split_docmodels']==sum(m['feature']>=0 for e in es for m in e['models'][protocol][family]);assert x['stored_band_coefficient_count']==sum(2*len(m['w']) for e in es for m in e['models'][protocol][family]);assert x['reachable_band_coefficient_count']==sum(int(np.asarray(m['reachable']).sum()) for e in es for m in e['models'][protocol][family])
        close(d['median_REFINED_TRUE_minus_CROSSED_TRUE_per_event'],statistics.median((e['gains']['REFINED']['TRUE']-e['gains']['CROSSED']['TRUE'])/e['N'] for e in es),1e-12)
        for family in FAMILIES[1:]:close(d['REFINED_TRUE_minus_controls'][family],statistics.median((e['gains']['REFINED']['TRUE']-e['gains']['REFINED'][family])/e['N'] for e in es),1e-12)
    d=r['summaries']['RECENT']['families']['TRUE']['REFINED'];criteria=dict(REFINED_TRUE_positive=d['median_gain_per_event']>0,REFINED_TRUE_above_SHARED=d['median_minus_SHARED_per_event']>0,REFINED_TRUE_above_OUTPUT_TRUE=d['median_minus_OUTPUT_TRUE_per_event']>0);assert r['criteria']==criteria and r['status']==('LIMITED_CONTEXT_PREDICATE_CREDIT' if all(criteria.values()) else 'NO_GAIN_IN_CONTEXT_PREDICATE_SCOPE')
    for name in ('CONTEXT','CODA_REFINEMENT','NULL'):
        glyphs=[0,1,588,589] if name=='CONTEXT' else [0,1,2];frames=[];cg=[];targets=[]
        for frame in range(4):
            for g in glyphs:
                target=50 if name=='NULL' or name=='CODA_REFINEMENT' and g==0 else 80 if name=='CONTEXT' and g<588 or name=='CODA_REFINEMENT' and g==1 else 20
                for i in range(100):frames.append(frame);cg.append(g);targets.append(int(i<target))
        cg=np.asarray(cg);n=len(cg);case=dict(glyph=cg,frame=np.asarray(frames),source=(cg%28>0).astype(int),t=np.asarray(targets),b=np.full(n,.5),z=np.full(n,.5));heldt=np.asarray(targets).reshape(-1,100)[:,::-1].reshape(-1)
        for protocol in PROTOCOLS:
            expected=learn(case,features['TRUE'],protocol);m=r['synthetic'][name][protocol];check_model(expected,m);leaf=np.zeros(n,dtype=int) if m['feature']<0 else features['TRUE'][cg,m['feature']]^m['invert'];v=np.asarray(m['w'])[leaf,case['source']];close(real_gain(case['b'],case['z'],heldt,v),r['synthetic'][name]['held_repeat_gain_bits'][protocol])
    sy=r['synthetic'];assert all(sy['CONTEXT'][p]['feature']>=0 for p in PROTOCOLS) and sy['CODA_REFINEMENT']['CROSSED']['feature']==-1 and sy['CODA_REFINEMENT']['REFINED']['feature']>=0 and all(sy['NULL'][p]['feature']==-1 for p in PROTOCOLS)
    read=np.load(HERE/'READ_CHECKS.npz',allow_pickle=False);p=np.arange(1,11175,dtype=float);p/=p.sum();offset=np.arange(11172);maxerr=0.;coverage={}
    for check in r['checks']:
        row=lookup['RECENT',check['index']];m=row['models'][check['protocol']][check['family']][0];g=check['context_glyph'];side=0 if m['feature']<0 else int(features[check['family']][g,m['feature']])^m['invert'];src=int(g%28>0);assert side==check['leaf'] and src==check['source'] and m['reachable'][side][src];key=(check['index'],check['protocol'],check['family']);coverage.setdefault(key,set()).add((side,src));k=check['program']['field'];stride=(588,28,1)[k];size=(19,21,28)[k];first=np.flatnonzero(offset//stride%size==check['program']['a']);second=first+(check['program']['b']-check['program']['a'])*stride;v=m['w'][side][src];exp=math.exp(v);mass=p[first]+p[second];den=p[first]*exp+p[second];out=p.copy();out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-read[check['key']])));maxerr=max(maxerr,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0) and np.array_equal(out[-2:],p[-2:])
    assert len(coverage)==24 and 48<=len(r['checks'])<=96
    for (index,protocol,family),seen in coverage.items():
        m=lookup['RECENT',index]['models'][protocol][family][0];assert seen=={(side,src) for side in range(len(m['w'])) for src in range(2) if m['reachable'][side][src]}
    cost=r['costs'];coeff=sum(2*len(m['w']) for e in models for fs in e['models'].values() for ms in fs.values() for m in ms);reachable=sum(int(np.asarray(m['reachable']).sum()) for e in models for fs in e['models'].values() for ms in fs.values() for m in ms);assert cost['selected_models']==count and cost['candidate_training_fold_models']==candidate_count and cost['stored_band_coefficient_count']==coeff and cost['reachable_band_coefficient_count']==reachable and cost['coefficient_payload_bytes']==coeff*8 and cost['compact_packet_bytes']=={p:len(v) for p,v in packets.items()};assert cost['feature_payload_bytes']==sum(features[k].nbytes for k in features.files) and cost['feature_archive_bytes']==(HERE/'FEATURES.npz').stat().st_size and cost['descriptor_bytes']==(HERE/'FEATURE_DESCRIPTOR.json').stat().st_size and cost['models_diagnostic_file_bytes']==(HERE/'MODELS.json').stat().st_size and cost['read_diagnostic_archive_bytes']==(HERE/'READ_CHECKS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(arc['PRE_'+p].nbytes for p in PARENTS)
    out=dict(status='PASS',all4_native_features_11172_coda_context=True,all132_cases_all_protocol_family_candidates_GHN_rank_KKT=True,all2112_packets_full_context_Read=True,all_raw_heldgains_frozen_references=True,changed_outerheld_isolation=witnesses,dense_all_reachable_combinations_count=len(r['checks']),dense_coverage_models=len(coverage),synthetic_context_coda_NULL=True,criteria_cost_hashes=True,audited_B63_B64_parent_ancestors_reused=True,max_dense_error=maxerr,result_sha256=o.sha(HERE/'RESULT.json'));(HERE/'AUDIT_AGGREGATE.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
