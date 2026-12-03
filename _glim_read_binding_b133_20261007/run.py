"""Synthetic certificate: different word bindings, equal current sufficient statistics."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent
sp=importlib.util.spec_from_file_location('b133_frozen_reader',ROOT/'_glim_subset_relation_b132_20261007'/'core.py')
c=importlib.util.module_from_spec(sp);sp.loader.exec_module(c)
load=c.load;sha=c.sha
def save(name,data):
    p=H/name;assert not p.exists(),p;p.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
verify();tick=time.perf_counter();codec=json.loads(json.dumps(c.chain.make_codec()))
assert codec==load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json')
WORLDS={'W1':['가','가','나','나','나','가','나','가','가'],'W2':['가','가','나','나','가','나','나','가','가']}
QUERIES=['가 나 ','나 나 '];EOS=c.chain.EOS
documents={name:{d:[*map(ord,' '.join(words)),EOS] for d in range(6)} for name,words in WORLDS.items()}
save('INPUT.json',{'world_words':WORLDS,'world_documents':{k:{str(d):y for d,y in v.items()} for k,v in documents.items()},
    'query_prefixes':QUERIES,'synthetic_symbols':216,'natural_rows_read':0})
parents={};states={};bindings={};query_records=[];source_book={};pool_book={};part_by_world={}
for prefix in QUERIES:
    rows=c.parent.rows({0:list(map(ord,prefix+'가'))},{0});query_records.append(rows[-1])
assert query_records[0][3]!=query_records[1][3] and query_records[0][4][3]!=query_records[1][4][3]
querykeys=[];addresses=[]
for row in query_records:
    s=row[4];assert not s[2] and c.chain.parent.state_active(s)
    keys=[(name,c.chain.parent.state_key(s,name)) for name,tau in c.chain.parent.LAYERS]
    querykeys.append(keys);addresses.append([c.chain.parent.word(w) for w in s[3]])
assert querykeys[0]==querykeys[1] and addresses[0]!=addresses[1]
save('QUERY_KEYS.json',{'used_keys_equal':True,'canonical_pair_addresses_different':True,'addresses':addresses,
    'used_keys':querykeys,'two_Han_frames':[[codec['native58'][y-0xac00] for y in r[3]] for r in query_records]})
for name,docs in documents.items():
    raw=c.chain.parent.parent_fit(docs,set(docs));parents[name]=raw
    rows=c.parent.rows(docs,set(docs));src=c.old.source(rows,'TRUE',codec,[]);d=c.old.data(rows,src)
    tab=c.tables(d);pool=c.old.glyph_tables(d,True);source_book[name]=tab;pool_book[name]=pool
    pairs=Counter()
    for row in rows:
        s=row[4]
        if c.chain.han(row[2]) and not s[2] and len(s[3])>=2:
            p,q=tuple(c.chain.parent.word(w) for w in s[3]);cc=c.chain.FIELDS[row[2]-0xac00][0]
            pairs[p,q,cc]+=1
    bindings[name]=pairs
    save(name+'_STATE.json',{'parent':c.chain.parent.parent_json(raw),'doc_source_C':c.legacy.sparse(tab.reshape(-1,19)),
        'pooled_glyph':[[[int(y),int(v)] for y,v in enumerate(row) if v] for row in pool],
        'binding_counts':[[[p,q,cc],n] for (p,q,cc),n in sorted(pairs.items(),key=lambda x:repr(x[0]))],
        'binding_is_reference_statistic_only':True})
    projected=c.chain.prepare_parent(raw);worldq=[];worldbase=[]
    for row in query_records:
        grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
        base=c.parent.base_prob(grid,projected);dd=c.old.data(grid,c.old.source(grid,'TRUE',codec,[]),base)
        prepared=c.legacy.prepare(dd,tab.sum(axis=0)[None],c.old.pooled_parts(dd,pool.sum(axis=0)))
        q=prepared['sep_q'];assert np.all(q>0) and abs(float(q.sum())-base[0,1])<1e-12
        worldq.append(q);worldbase.append(base)
    part_by_world[name]=(worldq,worldbase)
assert parents['W1']==parents['W2']
assert np.array_equal(source_book['W1'],source_book['W2']) and np.array_equal(pool_book['W1'],pool_book['W2'])
assert bindings['W1']!=bindings['W2']
probability=np.array([part_by_world[name][0] for name in WORLDS]);base=np.array([part_by_world[name][1] for name in WORLDS])
assert probability.shape==(2,2,11172) and np.array_equal(probability[0],probability[1])
assert np.array_equal(probability[:,0],probability[:,1])
np.savez_compressed(H/'PREDICTIONS.npz',probability=probability,base=base)
same=[]
for name,words in WORLDS.items():
    unigram=Counter(words);bigram=Counter(zip(words,words[1:]));trigram=Counter(zip(words,words[1:],words[2:]))
    same.append((unigram,bigram));save(name+'_TRIPLES.json',[[list(k),v*6] for k,v in sorted(trigram.items())])
assert same[0]==same[1]
summary={}
for name in WORLDS:
    values=[]
    for p,q in addresses:
        p,q=tuple(map(tuple,p)),tuple(map(tuple,q));cnt=[bindings[name].get((p,q,i),0) for i in range(19)]
        values.append({'count_C':cnt,'N':sum(cnt),'empirical_C':[v/sum(cnt) for v in cnt]})
    summary[name]=values
assert summary['W1'][0]['count_C']==summary['W1'][1]['count_C']
assert summary['W2'][0]['count_C']!=summary['W2'][1]['count_C']
out={'schema':'glim.b133.result.v1','status':'MECHANISM_REFUTED_READ_SUFFICIENCY_IN_SYNTHETIC_SCOPE',
    'parent_used_statistics_equal':True,'doc_source_C_equal':True,'pooled_glyph_equal':True,'word_unigram_and_bigram_equal':True,
    'word_trigram_equal':False,'canonical_pair_addresses_different':True,'query_used_keys_equal':True,
    'old_reader_probabilities_equal_across_worlds_and_queries':True,'probabilities_computed':int(probability.size),
    'counterfactual_word_binding_counts':summary,'synthetic_parent_fits':2,'new_natural_parent_fits':0,'natural_symbols':0,
    'new_condition_or_selection_learning':False,'new_natural_predictive_algorithm':False,'natural_B132_failure_cause_proven':False,
    'full_LM_cost_or_quality_gain':False,'stage2_percent':83,'ultimate_goal_percent':0,'whole_goal_status':'active',
    'seconds_internal':time.perf_counter()-tick}
save('RESULT.json',out);verify();print(json.dumps(out,ensure_ascii=False))
