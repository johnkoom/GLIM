import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json,math,statistics,struct,copy
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;R=HERE.parent
s=importlib.util.spec_from_file_location('b64_independent',R/'_glim_one_predicate_domains_b64_20261003/audit.py');base=importlib.util.module_from_spec(s);s.loader.exec_module(base)
s=importlib.util.spec_from_file_location('b66_trial',HERE/'core.py');trial=importlib.util.module_from_spec(s);s.loader.exec_module(trial)
o=base.o;FAMILIES=('TRUE','SHUFFLE','JAMO_BIN','JAMO_OH');MODES=('TRAIN_EXACT','DOC_CV');PARENTS=('BASE','RECENT','PAIR');RADIX=1<<21

def close(a,b,tol=1e-7):assert abs(a-b)<tol,(a,b)

def gain(case,v):
    exp=np.exp(v);den=case['z']+case['b']*exp
    return math.fsum(map(float,np.log2(np.where(case['t'],exp/den,1/den))))*math.log(2)

def reference_train(case,values):
    docs=np.unique(case['doc']);groups=len(values);shape=(len(docs),groups,2);dG=np.zeros(shape);dH=np.zeros(shape);dN=np.zeros(shape,dtype=int);remainingG=np.zeros(shape);remainingH=np.zeros(shape);remainingN=np.zeros(shape,dtype=int)
    residual=np.where(case['t'],case['z'],-case['b']);curvature=case['b']*case['z']
    for g in range(groups):
        for source in range(2):
            loc=np.flatnonzero((case['gi']==g)&(case['source']==source))
            for i,d in enumerate(docs):
                own=loc[case['doc'][loc]==d];rest=loc[case['doc'][loc]!=d]
                dG[i,g,source]=math.fsum(map(float,residual[own]));dH[i,g,source]=math.fsum(map(float,curvature[own]));dN[i,g,source]=len(own)
                remainingG[i,g,source]=math.fsum(map(float,residual[rest]));remainingH[i,g,source]=math.fsum(map(float,curvature[rest]));remainingN[i,g,source]=len(rest)
    G=np.asarray([[math.fsum(dG[:,g,s]) for s in range(2)] for g in range(groups)]);H=np.asarray([[math.fsum(dH[:,g,s]) for s in range(2)] for g in range(groups)]);N=dN.sum(axis=0)
    qmodel=base.learn(G,H,N,values);options=[dict(feature=-1,invert=0)]+[dict(feature=c['feature'],invert=c['invert']) for c in qmodel['candidate_training']];pool=[];penalty=qmodel['search_penalty_nats']
    for option in options:
        f=option['feature'];pattern=np.zeros(groups,dtype=int) if f<0 else values[:,f]^option['invert'];sides=[np.flatnonzero(pattern==a).tolist() for a in range(1 if f<0 else 2)];fits=[base.fit(G,H,N,rows) for rows in sides];w=np.asarray([x[3] for x in fits]);leaf=pattern[case['gi']];full=gain(case,w[leaf,case['source']]);doc_scores=[]
        for i,d in enumerate(docs):
            dw=np.asarray([base.fit(remainingG[i],remainingH[i],remainingN[i],rows)[3] for rows in sides]);use=case['doc']==d;sub={key:x[use] for key,x in case.items()};doc_scores.append(gain(sub,dw[leaf[use],case['source'][use]]))
        pool.append(dict(**option,leaf_G=[x[0] for x in fits],leaf_H=[x[1] for x in fits],leaf_N=[x[2] for x in fits],w=w.tolist(),Q=math.fsum(x[4] for x in fits),FIT_nats=full,CV_nats=math.fsum(doc_scores),doc_CV_nats=doc_scores))
    selected={}
    for mode,objective in (('TRAIN_EXACT','FIT_nats'),('DOC_CV','CV_nats')):
        rank=lambda x:round(x[objective]-(penalty if x['feature']>=0 else 0.),9);best=max(pool,key=lambda x:(rank(x),-x['feature']));selected[mode]=dict(**best,selection_score_nats=best[objective]-(penalty if best['feature']>=0 else 0.),rounded_selection_score=rank(best),search_penalty_nats=penalty)
    return dict(doc_ids=docs.astype(int).tolist(),train_N=len(case['t']),candidates=pool,selectors=selected,Q_control=qmodel),dict(G=dG,H=dH,N=dN,doc_ids=docs)

def check_candidate(expected,saved):
    for key in ('feature','invert','leaf_N'):assert expected[key]==saved[key]
    for key in ('leaf_G','leaf_H','w','doc_CV_nats'):assert np.max(np.abs(np.asarray(expected[key])-np.asarray(saved[key])))<1e-7
    for key in ('Q','FIT_nats','CV_nats','selection_score_nats','rounded_selection_score','search_penalty_nats'):
        if key in expected:close(expected[key],saved[key])
    for g,h,w in zip(saved['leaf_G'],saved['leaf_H'],saved['w']):
        for src in range(2):
            derivative=g[src]-(h[src]+.5)*w[src];assert -1<=w[src]<=1;assert abs(derivative)<1e-7 if -1<w[src]<1 else derivative>=-1e-7 if w[src]==1 else derivative<=1e-7

def check_training(expected,saved):
    assert expected['doc_ids']==saved['doc_ids'] and expected['train_N']==saved['train_N'];base.check_model(expected['Q_control'],saved['Q_control']);assert len(expected['candidates'])==len(saved['candidates'])
    for a,b in zip(expected['candidates'],saved['candidates']):check_candidate(a,b)
    for mode in MODES:check_candidate(expected['selectors'][mode],saved['selectors'][mode])

def main():
    lock=json.loads((HERE/'LOCK.json').read_text());assert all(o.sha(Path(x['path']))==x['sha256'] for x in lock['files']);r=json.loads((HERE/'RESULT.json').read_text());models=json.loads((HERE/'MODELS.json').read_text());stats=np.load(HERE/'TRAIN_STATS.npz',allow_pickle=False)
    b63=R/'_glim_nested_source_credit_b63_20261003';b64=R/'_glim_one_predicate_domains_b64_20261003';original=json.loads((b63/'RESULT.json').read_text());control=json.loads((b64/'RESULT.json').read_text());origmap={(e['parent'],e['index']):e for e in original['entries']};refmap={(e['parent'],e['index']):e for e in control['entries']}
    for kind,root in (('B63',b63),('B64',b64)):
        assert r['original_'+kind+'_result_sha256']==o.sha(root/'RESULT.json')==json.loads((root/'AUDIT.json').read_text())['result_sha256'];assert r['original_'+kind+'_audit_sha256']==o.sha(root/'AUDIT.json')
    for key,path in (('models_sha256','MODELS.json'),('train_stats_sha256','TRAIN_STATS.npz'),('read_checks_sha256','READ_CHECKS.npz')):assert r[key]==o.sha(HERE/path)
    packets={m:(HERE/('DEPLOYMENT_'+m+'.bin')).read_bytes() for m in MODES};cursor={m:0 for m in MODES}
    for m in MODES:assert r['packet_sha256'][m]==o.sha(HERE/('DEPLOYMENT_'+m+'.bin'))
    data,words,meta=o.reconstruct();assert meta==r['metadata'];prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());tr=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));ta=tr[data['q'][tr]>=0];assert (len(tr),len(ta))==(r['fit_whole'],r['fit_active'])
    source=json.loads((R/'_glim_field_substitution_input_b55_20261001/RESULT.json').read_text());eligible=[e for e in source['programs'][0]['entries'] if e['support']['eligible']];events={e['index']:e for e in base.ref.ref.make_events(data,ta,eligible)}
    parts=np.load(R/'_glim_unseen_pair_transfer_b61_20261003/PARTITIONS.npz',allow_pickle=False);features=np.load(b64/'FEATURES.npz',allow_pickle=False);descriptor=json.loads((b64/'FEATURE_DESCRIPTOR.json').read_text());desc=descriptor['features'];perms=descriptor['permutations'];docmap={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()};arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);q=arc['query'];lookup={(e['parent'],e['index']):e for e in r['entries']};reps={}
    for k in range(3):
        fr,ix=np.unique(parts['frame_'+str(k)],return_index=True);reps[k]=dict(zip(map(int,fr),map(int,ix)))
    encoder=base.trial.prev.c.old.old.encode_syllable;book=np.asarray([int(encoder(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64);allglyphs=np.arange(11172);candidate_count=0;selected_count=0;witnesses=[];deletion_witnesses=[];state_keys=set()
    for model in models:
        e=origmap[model['parent'],model['index']];ref=refmap[model['parent'],model['index']];row=lookup[model['parent'],model['index']];assert e['support_eligible'] and all(row[key]==model[key] for key in model);event=events[e['index']];k=e['program']['field'];glyph=(event['first']-0xac00).astype(int);group=parts['frame_'+str(k)][glyph];frames=np.asarray([x['frame'] for x in e['pair_states'][0]],dtype=np.uint64);allowed=np.isin(group,frames);docs=data['doc'][event['rows']];fold=np.asarray([docmap[int(d)] for d in docs]);firstkey=event['rows'].astype(np.uint64)*np.uint64(RADIX)+event['first'];secondkey=event['rows'].astype(np.uint64)*np.uint64(RADIX)+event['second'];aa=np.searchsorted(q,firstkey);bb=np.searchsorted(q,secondkey);assert np.array_equal(q[aa],firstkey) and np.array_equal(q[bb],secondkey);p,z_=arc['PRE_'+e['parent']][aa],arc['PRE_'+e['parent']][bb];b,z=p/(p+z_),z_/(p+z_);cases=[];indices=[reps[k][int(f)] for f in frames]
        for j in (0,1):
            use=allowed&(fold==j);cases.append(dict(b=b[use],z=z[use],t=event['t'][use],source=(event['phi'][use]>0).astype(int),gi=np.searchsorted(frames,group[use]),doc=docs[use]))
        for family in FAMILIES:
            values=features[str(k)+'_'+family][indices]
            for j in (0,1):
                expected,s=reference_train(cases[j],values);saved=model['models'][family][j];check_training(expected,saved);base.check_model(expected['Q_control'],ref['models'][family][j]);candidate_count+=len(expected['candidates'])
                if family=='TRUE':
                    for key,x in s.items():
                        name=e['parent']+'_'+str(e['index'])+'_'+str(j)+'_'+key;state_keys.add(name);assert np.max(np.abs(x-stats[name]))<1e-7
                    for name in ('G','H','N'):assert np.max(np.abs(s[name].sum(axis=0)-np.asarray([x[name] for x in e['pair_states'][j]])))<1e-7
                held=cases[1-j]
                for mode in MODES:
                    m=saved['selectors'][mode];key=str(k)+'_'+family;leaf=np.zeros(len(held['t']),dtype=int) if m['feature']<0 else features[key][glyph[allowed&(fold!=j)],m['feature']]^m['invert'];v=np.asarray(m['w'])[leaf,held['source']];close(gain(held,v)/math.log(2),row['held_folds'][j][mode][family]);pos=cursor[mode];header=struct.unpack_from('<HBBBBBB',packets[mode],pos);pos+=8;assert header==(e['index'],PARENTS.index(e['parent']),j,FAMILIES.index(family),m['feature'] if m['feature']>=0 else 255,m['invert'],len(m['w']));weights=np.frombuffer(packets[mode],dtype='<f8',count=2*len(m['w']),offset=pos).reshape(-1,2);pos+=weights.nbytes;cursor[mode]=pos;assert np.array_equal(weights,np.asarray(m['w']));selected_count+=1
                    expectedleaf=np.zeros(11172,dtype=int) if m['feature']<0 else features[key][:,m['feature']]^m['invert'];assert np.array_equal(expectedleaf,trial.old.leaf_read(m,family,k,allglyphs,book,perms,desc))
            if e['parent']=='RECENT' and len(witnesses)<4:
                altered=copy.deepcopy(cases);altered[1]['t']=1-altered[1]['t'];before=trial.compile_outer(cases,values);after=trial.compile_outer(altered,values);assert before[0]==after[0];witnesses.append(family)
                train=cases[0];doc=int(np.unique(train['doc'])[0]);changed=copy.deepcopy(train);changed['t'][train['doc']==doc]=1-changed['t'][train['doc']==doc];d0,di,G,H,N=trial.statistics(train,len(frames));d1,_,aG,aH,_=trial.statistics(changed,len(frames));assert np.array_equal(d0,d1);assert np.max(np.abs(G-aG))>1e-8;m=model['models'][family][0]['candidates'][1 if len(model['models'][family][0]['candidates'])>1 else 0];pattern=np.zeros(len(frames),dtype=int) if m['feature']<0 else values[:,m['feature']]^m['invert'];count=1 if m['feature']<0 else 2;leafG=np.asarray([G[:,pattern==i].sum(axis=1) for i in range(count)]);leafH=np.asarray([H[:,pattern==i].sum(axis=1) for i in range(count)]);altG=np.asarray([aG[:,pattern==i].sum(axis=1) for i in range(count)]);altH=np.asarray([aH[:,pattern==i].sum(axis=1) for i in range(count)]);assert np.max(np.abs(trial.without_document(leafG,leafH)[:,0]-trial.without_document(altG,altH)[:,0]))<1e-12;deletion_witnesses.append(family)
        for mode in MODES:
            for family in FAMILIES:close(row['gains'][mode][family],math.fsum(x[mode][family] for x in row['held_folds']))
        assert row['reference_Q']==ref['gains'];close(row['reference_PRIVATE'],e['gains']['PRIVATE_BOTH'],1e-12)
    assert len(models)==len(r['entries'])==len(lookup)==132 and selected_count==2112 and set(stats.files)==state_keys and len(witnesses)==len(deletion_witnesses)==4
    for mode in MODES:assert cursor[mode]==len(packets[mode])
    for parent in PARENTS:
        es=[e for e in r['entries'] if e['parent']==parent];assert len(es)==r['summaries'][parent]['supported_laws']==44
        for family in FAMILIES:
            d=r['summaries'][parent]['families'][family]
            for mode in MODES:
                x=d[mode];close(x['median_gain_per_event'],statistics.median(e['gains'][mode][family]/e['N'] for e in es),1e-12);close(x['median_minus_Q_per_event'],statistics.median((e['gains'][mode][family]-e['reference_Q'][family])/e['N'] for e in es),1e-12);close(x['median_minus_PRIVATE_per_event'],statistics.median((e['gains'][mode][family]-e['reference_PRIVATE'])/e['N'] for e in es),1e-12);assert x['split_docmodels']==sum(z['selectors'][mode]['feature']>=0 for e in es for z in e['models'][family]);assert x['band_coefficient_count']==sum(2*len(z['selectors'][mode]['w']) for e in es for z in e['models'][family])
            close(d['median_DOC_CV_minus_TRAIN_EXACT_per_event'],statistics.median((e['gains']['DOC_CV'][family]-e['gains']['TRAIN_EXACT'][family])/e['N'] for e in es),1e-12)
        for f in FAMILIES[1:]:close(r['summaries'][parent]['DOC_CV_TRUE_minus_controls'][f],statistics.median((e['gains']['DOC_CV']['TRUE']-e['gains']['DOC_CV'][f])/e['N'] for e in es),1e-12)
    d=r['summaries']['RECENT']['families']['TRUE']['DOC_CV'];criteria=dict(DOC_CV_positive=d['median_gain_per_event']>0,DOC_CV_above_Q=d['median_minus_Q_per_event']>0);assert r['criteria']==criteria and r['status']==('LIMITED_DOCUMENT_VALIDATED_SELECTION' if all(criteria.values()) else 'NO_GAIN_IN_DOCUMENT_SELECTION_SCOPE')
    for name in ('POSITIVE','NULL','SPURIOUS'):
        docs=[];groups=[];sources=[];targets=[]
        for doc in range(4):
            for group in range(4):
                for src in range(2):
                    count=50 if name=='NULL' or name=='SPURIOUS' and doc>0 else 80 if group<2 else 20
                    for i in range(100):docs.append(doc);groups.append(group);sources.append(src);targets.append(int(i<count))
        n=len(targets);case=dict(b=np.full(n,.5),z=np.full(n,.5),t=np.asarray(targets),gi=np.asarray(groups),doc=np.asarray(docs),source=np.asarray(sources));values=np.asarray([[0,0],[0,1],[1,0],[1,1]],dtype=np.int8);expected,_=reference_train(case,values);check_training(expected,r['synthetic'][name])
    sy=r['synthetic'];assert sy['POSITIVE']['selectors']['DOC_CV']['feature']==0 and sy['NULL']['selectors']['DOC_CV']['feature']==-1 and sy['SPURIOUS']['Q_control']['feature']==sy['SPURIOUS']['selectors']['TRAIN_EXACT']['feature']==0 and sy['SPURIOUS']['selectors']['DOC_CV']['feature']==-1
    read=np.load(HERE/'READ_CHECKS.npz',allow_pickle=False);offset=np.arange(11172);p=np.arange(1,11175,dtype=float);p/=p.sum();maxerr=0.
    for check in r['checks']:
        e=lookup['RECENT',check['index']];k=check['program']['field'];stride=(588,28,1)[k];size=(19,21,28)[k];first=np.flatnonzero(offset//stride%size==check['program']['a']);second=first+(check['program']['b']-check['program']['a'])*stride;m=e['models'][check['family']][0]['selectors']['DOC_CV'];leaf=np.zeros(len(first),dtype=int) if m['feature']<0 else features[str(k)+'_'+check['family']][first,m['feature']]^m['invert'];w=np.asarray(m['w'])[leaf];v=w.mean(axis=1)+check['phi']*(w[:,1]-w[:,0])/2;exp=np.exp(v);mass=p[first]+p[second];den=p[first]*exp+p[second];out=p.copy();out[first]=mass*p[first]*exp/den;out[second]=mass*p[second]/den;err=float(np.max(np.abs(out-read[check['key']])));maxerr=max(maxerr,err);assert err<1e-15 and abs(out.sum()-1)<1e-12 and np.all(out>0) and np.array_equal(out[-2:],p[-2:])
    assert len(r['checks'])==18;cost=r['costs'];coeff=sum(2*len(m['selectors'][mode]['w']) for e in models for ms in e['models'].values() for m in ms for mode in MODES);assert cost['candidate_training_fold_models']==candidate_count and cost['selected_models']==selected_count and cost['band_coefficient_count']==coeff and cost['coefficient_payload_bytes']==coeff*8 and cost['compact_packet_bytes']=={m:len(p) for m,p in packets.items()};assert cost['train_stats_payload_bytes']==sum(stats[k].nbytes for k in stats.files) and cost['train_stats_archive_bytes']==(HERE/'TRAIN_STATS.npz').stat().st_size and cost['models_diagnostic_file_bytes']==(HERE/'MODELS.json').stat().st_size and cost['read_diagnostic_archive_bytes']==(HERE/'READ_CHECKS.npz').stat().st_size and cost['reused_query_payload_bytes']==q.nbytes and cost['reused_PRE_probability_payload_bytes']==sum(arc['PRE_'+p].nbytes for p in PARENTS)
    out=dict(status='PASS',all132_raw_Unicode_cases_doc_GHN=True,all_candidate_direct_remaining_rows_CV_fit_scores=True,unchanged_B64_Q_pool_final_fits=True,all2112_selected_packets_fullglyph_Read=True,outerheld_changed_labels_isolation=witnesses,document_deleted_coeff_isolation=deletion_witnesses,all18_dense_legal_Read=True,synthetic_positive_NULL_spurious=True,all_criteria_summary_cost_hashes=True,audited_B63_B64_parent_feature_ancestors_reused=True,max_dense_error=maxerr,result_sha256=o.sha(HERE/'RESULT.json'));(HERE/'AUDIT.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))

if __name__=='__main__':main()
