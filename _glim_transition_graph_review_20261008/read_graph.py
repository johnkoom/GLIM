"""Read archived graph edges, not probabilities or predictions; no fitting."""
import json,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;OLD=R/'_glim_transition_sharing_proposal_20261008'
start=time.perf_counter();load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'GRAPH_READ.json').exists()
closure=load(OLD/'CLOSURE.json')
for e in closure['files']:assert sha(e['path'])==e['sha256']
book=load(R/'_glim_conditional_fields_b114_20261006'/'CODEC.json')
labels=['가','나','다','라','마','EOS'];out={};missing_examples={}
for rep in ('TRUE','JAMO'):
    M=load(OLD/(rep+'_MODEL.json'));G=load(OLD/(rep+'_GRAMMAR.json'));assert len(M['g'])<1000
    fields=[[format(v,'0'+str(w)+'b') for v in a] for a,w in zip(
        [book['cho_values'],book['jung_values'],book['jong_values']] if rep=='TRUE' else [range(19),range(21),range(28)],
        [21,14,23] if rep=='TRUE' else [5,5,5])]
    def code(label):
        if label=='EOS':return '1'
        x=ord(label)-44032;return '0'+fields[0][x//588]+fields[1][x//28%21]+fields[2][x%28]
    def edges(q,bits):
        first_missing=None
        for j,b in enumerate(bits):
            bit=int(b);g=M['g'][q] if q>=0 else -q-1
            successor=M['children'][q][bit] if q>=0 else -1
            if successor<0:
                if first_missing is None:first_missing={'bit_offset':j,'prior_state':q,'grammar':g}
                successor=-G[g]['child'][bit]-1
            q=successor
        return q,first_missing
    rows={};counts={}
    for q,g in enumerate(M['g']):
        if g!=0:continue
        rows[str(q)]={label:edges(q,code(label))[0] for label in labels}
        counts[str(q)]=M['counts'][q]
    # Canonicalize by observed glyph BFS; fallback -1 is not a learned role.
    todo=[M['root']];order={M['root']:0};i=0
    while i<len(todo):
        q=todo[i];i+=1
        for label in labels:
            dest=rows[str(q)][label]
            if dest>=0 and dest not in order:order[dest]=len(order);todo.append(dest)
    assert set(order)==set(map(int,rows))
    canonical=[{'counts':counts[str(q)],'next':{label:order.get(dest,-1) for label,dest in rows[str(q)].items()}} for q in todo]
    s0=rows[str(M['root'])]['가'];s1=rows[str(M['root'])]['나']
    a=rows[str(s0)]['다'];b=rows[str(s1)]['다']
    assert a!=b and rows[str(a)]['다']==a and rows[str(b)]['다']==b
    assert rows[str(a)]['라']>=0 and rows[str(a)]['마']==-1
    assert rows[str(b)]['마']>=0 and rows[str(b)]['라']==-1
    examples=[]
    for q in (a,b):
        dest,missing=edges(q,code('더'));assert missing is not None and dest==-1
        examples.append({'old_role_state':q,'final_state':dest,'first_missing':missing})
    out[rep]={'root':M['root'],'total_bit_states':len(M['g']),'glyph_boundary_states':len(rows),
      'bit_intermediate_states':len(M['g'])-len(rows),'raw_edges':rows,'canonical_graph':canonical,
      'source_roles':[a,b],'boundary_canonical_map':{str(q):v for q,v in order.items()}}
    missing_examples[rep]={'symbol':'더','scope':'static counterexample only, no expected target or likelihood',
      'paths':examples,'both_roles_erased_after_missing_path':True}
assert out['TRUE']['canonical_graph']==out['JAMO']['canonical_graph']
elapsed=time.perf_counter()-start;assert elapsed<10
payload={'scope':'STATIC_ARCHIVED_GRAPH_READ','models':out,'observed_alphabet_graph_isomorphic':True,
  'unobserved_path_counterexample':missing_examples,'whole_legal_output_probability_equivalence_claim':False,
  'new_fit_count':0,'new_scored_symbols':0,'static_read_seconds':elapsed,
  'source_hashes':{str(p):sha(p) for p in [OLD/'CLOSURE.json',OLD/'MODEL_FREEZE.json',OLD/'RESULT.json',
      OLD/'TRUE_MODEL.json',OLD/'JAMO_MODEL.json',OLD/'TRUE_GRAMMAR.json',OLD/'JAMO_GRAMMAR.json',
      R/'_glim_conditional_fields_b114_20261006'/'CODEC.json',R/'GLIM_DEFAULT_GOAL.md',H/'READ_SCOPE.md',H/'read_graph.py']}}
serialized=json.dumps(payload,ensure_ascii=False,indent=2)+'\n';assert len(serialized.encode('utf-8'))<1024**2
(H/'GRAPH_READ.json').write_text(serialized,encoding='utf-8')
print(json.dumps({'scope':payload['scope'],'seconds':elapsed,'boundary_states':7,'isomorphic':True,
  'missing_path_examples':missing_examples,'new_fits':0,'new_scored_symbols':0},ensure_ascii=False))
