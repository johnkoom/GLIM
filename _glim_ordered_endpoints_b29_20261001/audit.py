"""Independent B29 ordered-state, Counter ledger and conditional-KL verification."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,itertools,json,math
from collections import Counter
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('b26_reference',ROOT/'_glim_bit_mask_tree_b26_20261001/audit.py')
ref=importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)
CONFIG={'CURRENT_SINGLE':('CURRENT',False),'CURRENT_JOINT':('CURRENT',True),'TRUE_SINGLE':('TRUE',False),
        'TRUE_JOINT':('TRUE',True),'SHUFFLE_JOINT':('SHUFFLE',True),'TOKEN_JOINT':('TOKEN',True),
        'JAMO_JOINT':('JAMO',True),'UNDIR_JOINT':('UNDIR',True)}
COMPARATORS=('BASE','RECENT','PAIR','CURRENT_SINGLE','CURRENT_JOINT','UNDIR_JOINT')
MEMBERSHIPS={}

def independent_features(data,indices,words,variant,books,swap=False):
    key=variant if variant in books else 'TRUE'; width=68 if key=='JAMO' else 58
    if key not in MEMBERSHIPS:
        glyph=np.asarray([[int(c) for c in reversed(code)] for code in books[key]],dtype=np.uint8)
        first=np.zeros((len(words),width),dtype=np.uint8); last=first.copy()
        for wi,w in enumerate(words):
            if w: first[wi]=glyph[ord(w[0])-0xac00]; last[wi]=glyph[ord(w[-1])-0xac00]
        MEMBERSHIPS[key]=(first,last)
    first,last=MEMBERSHIPS[key]; a=data['b' if swap else 'a'][indices]; b=data['a' if swap else 'b'][indices]
    roles=('B.FIRST','B.LAST') if variant=='CURRENT' else ('OR.FIRST','OR.LAST','XOR.FIRST','XOR.LAST') if variant=='UNDIR' else ('B.FIRST','B.LAST','A.FIRST','A.LAST')
    matrices=[]; defs=[]
    for role in roles:
        source,pos=role.split('.'); table=first if pos=='FIRST' else last
        v=table[b] if source=='B' else table[a] if source=='A' else np.maximum(table[a],table[b]) if source=='OR' else (table[a]!=table[b]).astype(np.uint8)
        matrices.append(v); defs.extend([[role,i] for i in range(width)])
    sizes=np.asarray([len(w) for w in words]); la,lb=sizes[a],sizes[b]
    for role in (('LB',) if variant=='CURRENT' else ('MIN','MAX') if variant=='UNDIR' else ('LB','LA')):
        v=lb if role=='LB' else la if role=='LA' else np.minimum(la,lb) if role=='MIN' else np.maximum(la,lb)
        for threshold in (1,2,3,4): matrices.append((v<=threshold)[:,None]); defs.append([role,threshold])
    return np.hstack(matrices).astype(np.uint8),defs

def registered(defs,variant,joint):
    candidates=[(i,) for i in range(len(defs))]
    if not joint: return candidates
    fields=((0,19),(19,40),(40,68)) if variant=='JAMO' else ((0,18),(18,23),(23,33),(33,37),(37,53),(53,58))
    index={tuple(d):i for i,d in enumerate(defs)}
    roles=tuple(dict.fromkeys(d[0] for d in defs if '.' in d[0]))
    for role in roles:
        for lo,hi in fields:
            for bit in range(lo,hi-1): candidates.append(tuple(sorted((index[role,bit],index[role,bit+1]))))
    cross=[('B.FIRST','B.LAST')] if variant=='CURRENT' else [('OR.FIRST','XOR.FIRST'),('OR.LAST','XOR.LAST'),('OR.FIRST','OR.LAST'),('XOR.FIRST','XOR.LAST')] if variant=='UNDIR' else [('A.FIRST','B.FIRST'),('A.LAST','B.LAST'),('A.FIRST','A.LAST'),('B.FIRST','B.LAST')]
    for a,b in cross:
        for bit in range(68 if variant=='JAMO' else 58): candidates.append(tuple(sorted((index[a,bit],index[b,bit]))))
    return candidates

def values(X,rows,features):
    if len(features)==1: return X[rows,features[0]]
    return X[rows,features[0]]+2*X[rows,features[1]]

def verify_tree(X,K,y,nodes,candidates,archive,label):
    leaf_tables={}; totals={}; seen=set(); budget=[1]; blocks={i:Counter() for i in range(4)}
    def walk(ni,rows,depth):
        assert ni not in seen; seen.add(ni); node=nodes[ni]
        assert node['id']==ni and node['n']==len(rows) and node['depth']==depth
        selected=node['features']
        if depth<3 and len(rows)>=1024:
            _,ci=np.unique(K[rows],return_inverse=True)
            keys,pi=np.unique(ci.astype(np.uint64)*ref.R+y[rows],return_inverse=True)
            all_y=np.bincount(pi).astype(float); all_k=np.bincount(ci).astype(float); key_k=(keys//ref.R).astype(np.int64)
            best=0.; chosen_score=None
            for fs in candidates:
                codes=values(X,rows,fs); size=np.bincount(codes,minlength=4); active=np.flatnonzero(size); width=len(active)
                if width<2 or budget[0]+width-1>8 or size[active].min()<512: continue
                cy=np.bincount(pi*4+codes,minlength=len(all_y)*4).reshape(-1,4)
                ck=np.bincount(ci*4+codes,minlength=len(all_k)*4).reshape(-1,4)
                gain=0.
                for group in active:
                    keep=cy[:,group]>0
                    ratio=(cy[keep,group]/ck[key_k[keep],group])/(all_y[keep]/all_k[key_k[keep]])
                    gain+=float(np.sum(cy[keep,group]*np.log2(ratio)))
                penalty=math.log2(len(candidates))+math.log2(len(rows))+1; score=gain/(width-1)-penalty
                best=max(best,score)
                if selected is not None and tuple(selected)==fs: chosen_score=(score,gain,penalty)
            if selected is None: assert best<=1e-7
            else:
                assert chosen_score is not None and chosen_score[0]>0 and chosen_score[0]>=best-1e-7
                for key,v in zip(('score','gain_bits','penalty'),chosen_score): assert abs(node[key]-v)<1e-7
        else: assert selected is None
        if selected is None:
            if ni:
                table=ref.ledger(K[rows],y[rows]); leaf_tables[ni]=table
                totals[ni]=ref.verify_table(table,archive,label+'_'+str(ni))
                merged=Counter()
                for b in range(4): merged.update(ref.ledger(K[rows[rows%4==b]],y[rows[rows%4==b]]))
                assert merged==table
            return
        codes=values(X,rows,selected); groups=np.unique(codes); budget[0]+=len(groups)-1
        assert set(node['children'])=={str(int(g)) for g in groups}
        assert all(int((codes==g).sum())>=512 for g in groups)
        for g in groups: walk(node['children'][str(int(g))],rows[codes==g],depth+1)
    walk(0,np.arange(len(y)),0)
    assert seen==set(range(len(nodes))) and budget[0]<=8
    return leaf_tables,totals

def tree_prediction(X,K,y,base,nodes,tables,totals):
    p=base.copy()
    def visit(ni,rows):
        fs=nodes[ni]['features']
        if fs is None:
            if ni: p[rows]=ref.probability(tables[ni],totals[ni],K[rows],y[rows],base[rows],32)
            return
        choices=values(X,rows,fs)
        for key,child in nodes[ni]['children'].items(): visit(child,rows[choices==int(key)])
    visit(0,np.arange(len(y)))
    return p

def check_representation(words,meta,expected):
    from collections import defaultdict
    from glim_encoder import encode_syllable,decode_syllable
    g=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    states={}; anagrams=defaultdict(list); partial=defaultdict(list)
    blob=(HERE/'STATE_TRUE.bin').read_bytes(); cursor=0
    for wi,w in enumerate(words):
        bits=''.join(encode_syllable(c) for c in w); state=(len(w),int(bits,2) if bits else 0)
        n=int.from_bytes(blob[cursor:cursor+4],'little'); cursor+=4
        length=(58*n+7)//8; value=int.from_bytes(blob[cursor:cursor+length],'big'); cursor+=length
        assert state==(n,value)
        if wi in g:
            assert ''.join(decode_syllable(bits[i:i+58]) for i in range(0,len(bits),58))==w
            states[wi]=state; anagrams[''.join(sorted(w))].append(wi)
            partial[(len(w),encode_syllable(w[0]),encode_syllable(w[-1]))].append(wi)
    assert cursor==len(blob) and len(set(states.values()))==len(g)
    assert all(len({states[i] for i in group})==len(group) for group in anagrams.values())
    assert ref.sha(HERE/'STATE_TRUE.bin')==expected['state_sha256']
    assert expected['grow_word_values']==len(g) and expected['grow_state_collisions']==0
    assert expected['natural_permutation_groups']==sum(len(v)>1 for v in anagrams.values())
    assert expected['partial_first_last_exact_length_collision_words']==sum(len(v) for v in partial.values() if len(v)>1)
    assert expected['partial_first_last_exact_length_collision_groups']==sum(len(v)>1 for v in partial.values())
    assert expected['grow_payload_bytes']==sum(4+(58*len(words[i])+7)//8 for i in g)
    assert expected['grow_utf8_bytes']==sum(len(words[i].encode()) for i in g)
    assert expected['all_word_cache_payload_bytes']==len(blob)
    assert expected['max_grow_syllables']==max(len(words[i]) for i in g)
    assert ''.join(encode_syllable(c) for c in '가나다')!=''.join(encode_syllable(c) for c in '다나가')

def main():
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf8'))
    assert all(ref.sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); models=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    assert ref.sha(HERE/'MODEL.json')==result['model_sha256'] and ref.sha(HERE/'TABLES.npz')==result['tables_sha256']
    data,words,meta=ref.reconstruct(); assert meta==result['metadata']
    check_representation(words,meta,result['representation'])
    _,c2index=np.unique(data['c2'],return_inverse=True); K=data['u'].astype(np.uint64)*65536+c2index.astype(np.uint64)
    recent=data['b'].astype(np.uint64)*(1<<32)+K; pair=data['a'].astype(np.uint64)*(1<<48)+recent
    g=np.flatnonzero(data['part']==0); cal=np.flatnonzero(data['part']==1); dev=np.flatnonzero(data['part']==2)
    ga=g[data['q'][g]>=0]; ca=cal[data['q'][cal]>=0]; da=dev[data['q'][dev]>=0]
    pc=np.flatnonzero(data['q'][cal]>=0); pd=np.flatnonzero(data['q'][dev]>=0)
    archive=np.load(HERE/'TABLES.npz',allow_pickle=False); tables={}; totals={}
    for name in ('U','c1','c2','u','RECENT','PAIR'):
        rows=g if name in ('U','c1','c2') else ga
        addr=np.zeros(len(rows),dtype=np.uint64) if name=='U' else K[rows] if name=='K' else recent[rows] if name=='RECENT_K' else pair[rows] if name=='PAIR_K' else ref.address(data,name)[rows]
        tables[name]=ref.ledger(addr,data['y'][rows]); totals[name]=ref.verify_table(tables[name],archive,'BASE_'+name)
    def baseline(indices):
        y=data['y'][indices]; act=np.flatnonzero(data['q'][indices]>=0)
        p=ref.probability(tables['U'],totals['U'],np.zeros(len(y)),y,ref.UNIFORM,1)
        for name in ('c1','c2'): p=ref.probability(tables[name],totals[name],data[name][indices],y,p,16)
        for name,addr in (('u',data['u']),): p[act]=ref.probability(tables[name],totals[name],addr[indices][act],y[act],p[act],32)
        r=p.copy(); r[act]=ref.probability(tables['RECENT'],totals['RECENT'],ref.address(data,'RECENT')[indices][act],y[act],p[act],32)
        pp=p.copy(); pp[act]=ref.probability(tables['PAIR'],totals['PAIR'],ref.address(data,'PAIR')[indices][act],y[act],r[act],32)
        return {'BASE':p,'RECENT':r,'PAIR':pp}
    bc=baseline(cal); bd=baseline(dev); predictions=dict(bd); cb=ref.books(); proofs={}
    original=json.loads((ROOT/'_glim_bit_mask_tree_b26_20261001/RESULT.json').read_text(encoding='utf8'))
    assert original['metadata']==meta
    for name in ('BASE','RECENT','PAIR'): assert abs((-np.log2(bd[name])).mean()-original['metrics'][name]['bpc'])<1e-12
    for name,(variant,joint) in CONFIG.items():
        model=models[name]; X,defs=independent_features(data,ga,words,variant,cb)
        assert defs==model['features']; candidates=registered(defs,variant,joint)
        assert [list(fs) for fs in candidates]==model['candidates']
        nt,ns=verify_tree(X,K[ga],data['y'][ga],model['nodes'],candidates,archive,name); del X
        X,_=independent_features(data,ca,words,variant,cb)
        cp=tree_prediction(X,K[ca],data['y'][ca],bc['RECENT'][pc],model['nodes'],nt,ns); del X
        q=data['q'][ca]; evidence=[float(np.log2(cp[q==i]/bc['RECENT'][pc][q==i]).sum()) for i in range(5)]
        gamma=1/(1+np.exp2(np.clip(10-np.asarray(evidence),-1023,1023)))
        assert np.allclose(evidence,result['gate'][name]['evidence_bits'],rtol=0,atol=1e-8)
        assert np.allclose(gamma,result['gate'][name]['gamma'],rtol=0,atol=1e-10)
        X,_=independent_features(data,da,words,variant,cb)
        dp=tree_prediction(X,K[da],data['y'][da],bd['RECENT'][pd],model['nodes'],nt,ns); del X
        raw=bd['RECENT'].copy(); raw[pd]=dp; assert abs((-np.log2(raw)).mean()-result['raw_tree_bpc'][name])<1e-10
        dq=data['q'][da]; full=bd['RECENT'].copy(); full[pd]=(1-gamma[dq])*full[pd]+gamma[dq]*dp; predictions[name]=full
        if name in ('TRUE_JOINT','UNDIR_JOINT'):
            X,_=independent_features(data,da,words,variant,cb,True)
            sp=tree_prediction(X,K[da],data['y'][da],bd['RECENT'][pd],model['nodes'],nt,ns); del X
            sf=bd['RECENT'].copy(); sf[pd]=(1-gamma[dq])*sf[pd]+gamma[dq]*sp
            if name=='TRUE_JOINT': predictions['SWAP']=sf
            else: assert np.array_equal(sf,full)
        selected=[n['features'] for n in model['nodes'] if n['features'] is not None]
        stats={'candidate_count':len(candidates),'leaves':sum(n['features'] is None for n in model['nodes']),
               'selected_conditions':[[defs[f] for f in fs] for fs in selected],
               'source_A_used':any((defs[f][0].startswith(('A.','OR.','XOR.')) or defs[f][0] in ('LA','MIN','MAX')) for fs in selected for f in fs),
               'selected_joint_nodes':sum(len(fs)>1 for fs in selected),'leaf_output_entries':sum(len(t) for t in nt.values()),
               'logical_array_bytes':sum(sum(archive[name+'_'+str(ni)+'_'+key].nbytes for key in ('address','total','key','count')) for ni in nt)}
        assert stats==result['tree_storage'][name]
        proofs[name]={'candidates':len(candidates),'leaves':stats['leaves'],'K_conditional_splits_Counter_ledgers_compose':'PASS'}
        del nt,ns
    trained=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    novel=np.asarray([q>=0 and (a not in trained or b not in trained) for a,b,q in zip(data['a'][dev],data['b'][dev],data['q'][dev])])
    newids=(set(data['a'][dev][novel])|set(data['b'][dev][novel]))-trained
    counts={'grow_symbols':len(g),'local_cal_symbols':len(cal),'dev_symbols':len(dev),'dev_documents':len(set(data['doc'][dev])),
            'dev_author_keys':2,'dev_active_positions':len(da),'new_word_positions':int(novel.sum()),
            'new_word_documents':len(set(data['doc'][dev][novel])),'new_word_values':len(newids),
            'new_word_nonempty_positions':int((novel&(data['q'][dev]>0)).sum())}
    assert counts==result['counts']
    input_pass=counts['dev_documents']>=20 and len(dev)>=30000 and novel.sum()>=500 and counts['new_word_documents']>=8 and len(newids)>=20 and counts['new_word_nonempty_positions']>=200
    assert bool(input_pass)==result['input_pass']
    losses={k:-np.log2(v) for k,v in predictions.items()}
    masks={'active_bits_per_position':data['q'][dev]>=0,'nonempty_bits_per_position':data['q'][dev]>0,
           'new_word_bits_per_position':novel,'new_word_nonempty_bits_per_position':novel&(data['q'][dev]>0)}
    for name,v in losses.items():
        assert np.all(np.isfinite(v)) and np.all(v>=0)
        metrics={'bpc':v.mean(),'bits':v.sum(),**{k:v[m].mean() for k,m in masks.items()}}
        assert all(abs(value-result['metrics'][name][k])<1e-8 for k,value in metrics.items())
    for d in result['documents']:
        mask=data['doc'][dev]==d['doc_index']; assert int(mask.sum())==d['n']
        for k,v in losses.items(): assert abs(v[mask].sum()-d['bits'][k])<1e-8
    metric=result['metrics']; best=min(COMPARATORS,key=lambda k:metric[k]['bpc']); docs=result['documents']
    n=np.asarray([d['n'] for d in docs]); delta=np.asarray([d['bits'][best]-d['bits']['TRUE_JOINT'] for d in docs])
    rng=np.random.default_rng(2901); samples=[]
    for _ in range(1000):
        ix=rng.integers(0,len(docs),size=len(docs)); samples.append(delta[ix].sum()/n[ix].sum())
    ci={'lower':float(np.quantile(samples,.025)),'upper':float(np.quantile(samples,.975)),
        'positive_documents':int((delta>0).sum()),'negative_documents':int((delta<0).sum()),'comparator':best}
    assert ci==result['document_ci']
    gains={k:metric[k]['bpc']-metric['TRUE_JOINT']['bpc'] for k in (*COMPARATORS,'TRUE_SINGLE','SHUFFLE_JOINT','TOKEN_JOINT','JAMO_JOINT','SWAP')}
    layers={k:metric['CURRENT_JOINT'][k]-metric['TRUE_JOINT'][k] for k in ('nonempty_bits_per_position','new_word_bits_per_position')}
    passed=gains[best]>=.002 and ci['lower']>0 and gains['TRUE_SINGLE']>=.002 and all(v>=.005 for v in layers.values()) and all(gains[k]>=.002 for k in ('SHUFFLE_JOINT','TOKEN_JOINT','SWAP'))
    signal=gains['CURRENT_JOINT']>0 and any(v>0 for v in layers.values())
    status='INCONCLUSIVE_INPUT_SAMPLE' if not input_pass else 'RELATION_ORDERED_SIGNAL_EXPLORATORY' if passed else 'LIMITED_SIGNAL' if signal else 'NO_GAIN_IN_SCOPE'
    assert status==result['status'] and bool(passed)==result['gates']['all_gates_pass']
    assert gains==result['gates']['full_bpc_gains'] and layers==result['gates']['layer_current_joint_gains']
    audit={'status':'PASS','hashes_state_K_partitions':'PASS','model_proofs':proofs,'frozen_probabilities_gate_metrics_CI_verdict':'PASS',
           'UNDIR_swap_exact':True,'fixed_structure_compose':'PASS','positive_joint_probability':'normalized positive uniform base plus count/backoff/mixture algebra',
           'result_sha256':ref.sha(HERE/'RESULT.json')}
    (HERE/'AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8'); print(json.dumps(audit))

if __name__=='__main__': main()
