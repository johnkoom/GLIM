"""B29 lossless ordered source state, partial endpoints, original RECENT parent."""
import json,sys
from collections import defaultdict
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent; old=core.old

def representation(words,meta,books):
    book=books['TRUE']; inv={v:chr(0xac00+i) for i,v in enumerate(book)}; assert len(inv)==11172
    assert all(core.unpack((1,v),inv)==chr(0xac00+i) for i,v in enumerate(book))
    states=[core.pack(w,book) for w in words]
    g=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    assert all(core.unpack(states[i],inv)==words[i] for i in g)
    assert len({states[i] for i in g})==len(g)
    anagrams=defaultdict(list); partial=defaultdict(list)
    for i in g:
        anagrams[''.join(sorted(words[i]))].append(i)
        n,w=states[i]; partial[(n,w>>(58*(n-1)),w&((1<<58)-1))].append(i)
    assert all(len({states[i] for i in v})==len(v) for v in anagrams.values())
    for state in ((1,0),(0,1),(-1,0),(1,1<<58)):
        try: core.unpack(state,inv)
        except ValueError: pass
        else: raise AssertionError('Invalid state accepted')
    assert core.pack('가나다',book)!=core.pack('다나가',book)
    assert core.unpack(core.pack('가',book),inv)=='가' and core.unpack(core.pack('나',book),inv)=='나'
    out=bytearray()
    for n,w in states: out.extend(n.to_bytes(4,'little')); out.extend(w.to_bytes((58*n+7)//8,'big'))
    (HERE/'STATE_TRUE.bin').write_bytes(out)
    return {'status':'PASS','canonical_codewords':11172,'grow_word_values':len(g),'grow_state_collisions':0,
            'natural_permutation_groups':sum(len(v)>1 for v in anagrams.values()),'all_permutations_distinguished':True,
            'partial_first_last_exact_length_collision_words':sum(len(v) for v in partial.values() if len(v)>1),
            'partial_first_last_exact_length_collision_groups':sum(len(v)>1 for v in partial.values()),
            'grow_payload_bytes':sum(4+(58*states[i][0]+7)//8 for i in g),'grow_utf8_bytes':sum(len(words[i].encode()) for i in g),
            'all_word_cache_payload_bytes':len(out),'all_word_cache_python_objects_bytes':sys.getsizeof(states)+sum(sys.getsizeof(s)+sys.getsizeof(s[0])+sys.getsizeof(s[1]) for s in states),
            'max_grow_syllables':max(states[i][0] for i in g),'state_sha256':old.sha(HERE/'STATE_TRUE.bin')}

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8')); assert all(old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    data,words,meta=old.dataset(); books=old.codebooks(); rep=representation(words,meta,books)
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]; pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    _,c2id=np.unique(data['c2'],return_inverse=True); K=data['u']*65536+c2id.astype(np.uint64)
    tables=old.base_model(data,g); bc=old.base_predictions(data,cal,tables); bd=old.base_predictions(data,dev,tables)
    past=json.loads((ROOT/'_glim_bit_mask_tree_b26_20261001/RESULT.json').read_text(encoding='utf8')); assert past['metadata']==meta
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bd[name])).mean()-past['metrics'][name]['bpc'])<1e-12
    predictions=dict(bd); raw_bpc={}; gates={}; models={}; storage={}; archive={}; features=core.Features(words,books)
    for name,t in tables.items(): t.save(archive,'BASE_'+name)
    for name,(variant,joint) in core.MODELS.items():
        X,defs=features.get(data,ga,variant); candidates=core.family(defs,variant,joint)
        nodes,nt=core.joint.train(X,K[ga],data['y'][ga],candidates); del X
        models[name]={'nodes':nodes,'features':defs,'candidates':[list(c) for c in candidates]}
        for ni,t in nt.items(): t.save(archive,name+'_'+str(ni))
        X,_=features.get(data,ca,variant); cp=core.joint.predict(X,K[ca],data['y'][ca],bc['RECENT'][pc],nodes,nt); del X
        cq=data['q'][ca]; evidence=[float(np.log2(cp[cq==q]/bc['RECENT'][pc][cq==q]).sum()) for q in range(5)]; gamma=old.gamma_from_evidence(evidence)
        gates[name]={'evidence_bits':evidence,'gamma':gamma.tolist()}
        X,_=features.get(data,da,variant); dp=core.joint.predict(X,K[da],data['y'][da],bd['RECENT'][pd],nodes,nt); del X
        raw=bd['RECENT'].copy(); raw[pd]=dp; raw_bpc[name]=float((-np.log2(raw)).mean())
        dq=data['q'][da]; full=bd['RECENT'].copy(); full[pd]=(1-gamma[dq])*full[pd]+gamma[dq]*dp; predictions[name]=full
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            X,_=features.get(data,da,variant,True); sp=core.joint.predict(X,K[da],data['y'][da],bd['RECENT'][pd],nodes,nt); del X
            swapped=bd['RECENT'].copy(); swapped[pd]=(1-gamma[dq])*swapped[pd]+gamma[dq]*sp
            if name=='TRUE_JOINT': predictions['SWAP']=swapped
            else: assert np.array_equal(swapped,full)
        selected=[n['features'] for n in nodes if n['features'] is not None]
        storage[name]={'candidate_count':len(candidates),'leaves':sum(n['features'] is None for n in nodes),'selected_conditions':[[defs[f] for f in fs] for fs in selected],
                       'source_A_used':any(defs[f][0].startswith(('A.','OR.','XOR.')) or defs[f][0] in ('LA','MIN','MAX') for fs in selected for f in fs),
                       'selected_joint_nodes':sum(len(fs)>1 for fs in selected),'leaf_output_entries':sum(len(t.key) for t in nt.values()),
                       'logical_array_bytes':sum(sum(getattr(t,k).nbytes for k in ('address','total','key','count')) for t in nt.values())}
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])]); newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts={'grow_symbols':len(g),'local_cal_symbols':len(cal),'dev_symbols':len(dev),'dev_documents':len(set(data['doc'][dev])),'dev_author_keys':2,'dev_active_positions':len(da),
            'new_word_positions':int(novel.sum()),'new_word_documents':len(set(data['doc'][dev][novel])),'new_word_values':len(newids),'new_word_nonempty_positions':int((novel&(data['q'][dev]>0)).sum())}
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200
    for p in predictions.values(): assert np.all((p>0)&(p<=1)&np.isfinite(p))
    losses={k:-np.log2(p) for k,p in predictions.items()}; metrics=old.summarize(losses,data,dev,novel); best=min(core.COMPARATORS,key=lambda k:metrics[k]['bpc'])
    docs=[]
    for di in sorted(set(data['doc'][dev])):
        mask=data['doc'][dev]==di; docs.append({'doc_index':int(di),'n':int(mask.sum()),'bits':{k:float(v[mask].sum()) for k,v in losses.items()}})
    ns=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs]); ix=np.random.default_rng(2901).integers(0,len(docs),size=(1000,len(docs)))
    est=delta[ix].sum(axis=1)/ns[ix].sum(axis=1); ci={'lower':float(np.quantile(est,.025)),'upper':float(np.quantile(est,.975)),'positive_documents':int((delta>0).sum()),'negative_documents':int((delta<0).sum()),'comparator':best}
    status,decision=core.joint.decide(metrics,ci,bool(input_pass)); status=status.replace('RELATION_JOINT_SIGNAL_EXPLORATORY','RELATION_ORDERED_SIGNAL_EXPLORATORY')
    (HERE/'MODEL.json').write_text(json.dumps(models,indent=2),encoding='utf8'); np.savez(HERE/'TABLES.npz',**archive)
    result={'status':status,'representation':rep,'original_baselines_reproduced':True,'counts':counts,'input_pass':bool(input_pass),'metrics':metrics,'raw_tree_bpc':raw_bpc,'gate':gates,'tree_storage':storage,
            'document_ci':ci,'gates':decision,'documents':docs,'metadata':meta,'model_sha256':old.sha(HERE/'MODEL.json'),'tables_sha256':old.sha(HERE/'TABLES.npz'),
            'UNDIR_swap_exact':True,'claim_boundary':'ordered full State, bounded first/last Read, previously exposed exploratory natural DEV'}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf8'); print(json.dumps({k:result[k] for k in ('status','representation','counts','raw_tree_bpc','gates','document_ci','tree_storage')}))

if __name__=='__main__': main()
