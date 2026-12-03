"""Audit existing learned choices and partial predicates without training."""
import hashlib
import json
import math
import struct
import sys
from collections import Counter
from itertools import combinations
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
ROUTE=ROOT/'_glim_context_routes_20260919'
TREE=ROOT/'_glim_relation_first_20260915'
sys.path.insert(0,str(ROOT))
import glim_encoder as enc

def read(p): return json.loads(Path(p).read_text(encoding='utf8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(name,value):
    with (HERE/name).open('x',encoding='utf8') as f: json.dump(value,f,ensure_ascii=False,indent=2)
def signature(codes,bit): return bytes((codes[c]>>bit)&1 for c in range(0xac00,0xd7a4))
def classkey(sig): return min(sig,bytes(1-x for x in sig))
def predicates(pair): return [(0,pair[0]),(1,pair[1])]
def address(h,pair,codes): return 2*((codes[h[0]]>>pair[0])&1)+((codes[h[1]]>>pair[1])&1)

def leaf_nodes(t,path=()):
    if 'bit' not in t: return [dict(path=list(path),label=t['prediction'],contexts=t['contexts'])]
    return leaf_nodes(t['zero'],path+((t['bit'],0),))+leaf_nodes(t['one'],path+((t['bit'],1),))
def nodes(t):
    if 'bit' not in t: return []
    return [t['bit']]+nodes(t['zero'])+nodes(t['one'])
def predict(t,h,codes):
    while 'bit' in t:
        pos,bit=divmod(t['bit'],58)
        t=t['one' if (codes[h[pos]]>>bit)&1 else 'zero']
    return t['prediction']
def role_description(bit):
    if bit<23: role,jamos,chars='jong',enc.JONGSUNG_LIST,[chr(0xac00+i) for i in range(28)]
    elif bit<37: role,jamos,chars='jung',enc.JUNGSUNG_LIST,[chr(0xac00+i*28) for i in range(21)]
    else: role,jamos,chars='cho',enc.CHOSUNG_LIST,[chr(0xac00+i*588) for i in range(19)]
    return dict(role=role,one_values=[j or '(없음)' for j,c in zip(jamos,chars) if (int(enc.encode_syllable(c),2)>>bit)&1])

def main():
    paths=[ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'_glim_boundary_alternatives_20260919/MODEL.json']
    paths += [ROUTE/n for n in ('MODEL_LOCK.json','DOCUMENT_CHOICES.json','PREDICTIONS.json','WARM_STATE.json','FINAL_STATE.json','BANK_TRACE.bin','RESULT.json','run.py')]
    paths += [TREE/n for n in ('MODEL_LOCK.json','PREDICTIONS.json','RESULT.json','run.py')]
    dump('LOCK.json',dict(protected={str(p):sha(p) for p in paths},code={n:sha(HERE/n) for n in ('CONTRACT.md','run.py','audit.py','watch.py')}))
    lock=read(ROUTE/'MODEL_LOCK.json');pairs=lock['pairs']
    codes={n:{int(c):v for c,v in lock[k].items()} for n,k in [('TRUE','true_codes'),('SHUFFLE','shuffle_codes')]}
    assert len(pairs)==64 and all(int(enc.encode_syllable(chr(c)),2)==v for c,v in codes['TRUE'].items())
    bits=sorted(set(b for p in pairs for b in p))
    signatures={n:{b:signature(code,b) for b in bits} for n,code in codes.items()}
    classes={n:{b:classkey(s) for b,s in ss.items()} for n,ss in signatures.items()}
    rawpred=[x for pair in pairs for x in predicates(pair)]
    bank={}
    for n in codes:
        normalized={b:min(k for k,v in classes[n].items() if v==classes[n][b]) for b in bits}
        unique=sorted(set(rawpred))
        canonical=sorted(set((pos,normalized[b]) for pos,b in rawpred))
        bank[n]=dict(extractions_naive=len(rawpred),unique_position_bits=len(unique),
                     unique_up_to_complement=len(canonical),equivalent_partition_pairs=[],
                     duplicate_column_groups=[sorted(bs) for bs in ({b for b in bits if normalized[b]==v} for v in sorted(set(normalized.values()))) if len(bs)>1])
        for a,b in combinations(range(64),2):
            if all(classes[n][pairs[a][pos]]==classes[n][pairs[b][pos]] for pos in range(2)):
                bank[n]['equivalent_partition_pairs'].append([a,b])
    # Same-info TOKEN truth table uses Unicode IDs as addresses.
    feature_tables={n:[tuple(ss[b][i] for b in bits) for i in range(11172)] for n,ss in signatures.items()}
    bit_index={b:i for i,b in enumerate(bits)}
    choices=read(ROUTE/'DOCUMENT_CHOICES.json');bydoc={r['doc']:r for r in choices}
    predictions=read(ROUTE/'PREDICTIONS.json')
    assert len(choices)==17 and len(predictions)<20000
    totals={n:Counter() for n in codes}; details={n:{} for n in codes}
    selected_ids={n:set() for n in codes}
    token_checks=0
    refchecks=0;maxerr=0.
    parent_result=read(ROUTE/'RESULT.json')
    test_hh=sum(all(0xac00<=c<=0xd7a3 for c in e['h']) for e in predictions)
    warm_hh=parent_result['trace_rows']-test_hh
    with (ROUTE/'BANK_TRACE.bin').open('rb') as trace:
        trace.seek(warm_hh*1024)
        for e in predictions:
            h=e['h'];hh=all(0xac00<=c<=0xd7a3 for c in h)
            vals=struct.unpack('<128d',trace.read(1024)) if hh else None
            for name,code in codes.items():
                if not hh:
                    assert e['probabilities']['CONTEXT_'+name]==e['probabilities']['BASE']
                    continue
                # Verify all bank addresses against cached scalar features and token truth table.
                cache={(pos,b):(code[h[pos]]>>b)&1 for pos,b in set(rawpred)}
                for pair in pairs:
                    target=address(h,pair,code)
                    got=2*cache[0,pair[0]]+cache[1,pair[1]]
                    tab=2*feature_tables[name][h[0]-0xac00][bit_index[pair[0]]]+feature_tables[name][h[1]-0xac00][bit_index[pair[1]]]
                    assert target==got==tab
                    token_checks+=1
                gate=address(h,pairs[0],code)
                j=bydoc[e['doc']]['context_choices'][name][gate]
                selected_ids[name].add(j)
                need=predicates(pairs[0])+(predicates(pairs[j]) if j>=0 else [])
                canonical={(p,classes[name][b]) for p,b in need}
                shared=len(need)-len(set(need))
                totals[name]['events']+=1
                totals[name]['naive_gate_and_selected_extractions']+=len(need)
                totals[name]['unique_extractions']+=len(set(need))
                totals[name]['unique_up_to_complement']+=len(canonical)
                totals[name]['reused_extractions']+=shared
                totals[name]['events_with_reuse']+=shared>0
                key=f'{gate}:{j}'
                item=details[name].setdefault(key,dict(gate=gate,candidate=j,pair=pairs[j] if j>=0 else None,
                      shared_predicates=sorted(set(predicates(pairs[0]))&set(predicates(pairs[j]))) if j>=0 else [],events=0,raw_gain_vs_fixed_bits=0.))
                item['events']+=1
                if e['y']!=0x110000:
                    item['raw_gain_vs_fixed_bits']+=math.log2(e['probabilities']['CONTEXT_'+name]/e['probabilities'].get('FIXED_'+name,e['probabilities']['GLOBAL_'+name]))
                ref=e['probabilities']['BASE'] if j<0 else vals[(0 if name=='TRUE' else 64)+j]
                maxerr=max(maxerr,abs(ref-e['probabilities']['CONTEXT_'+name]))
                refchecks+=1
        assert not trace.read(1)
    for name in totals:
        totals[name]['saved_fraction']=totals[name]['reused_extractions']/totals[name]['naive_gate_and_selected_extractions']
    states={n:read(ROUTE/f'{n}_STATE.json') for n in ('WARM','FINAL')}
    marginals=[]
    for name in codes:
        ids=sorted(i for i in selected_ids[name] if i>=0)
        for a,b in combinations(ids,2):
            shared=set(predicates(pairs[a]))&set(predicates(pairs[b]))
            for pos,bit in sorted(shared):
                row=dict(representation=name,candidates=[a,b],shared=[pos,bit],states={})
                for sn,state in states.items():
                    ga,gb=state['groups'][name][a],state['groups'][name][b]
                    matches=[]
                    for value in (0,1):
                        def aggregate(groups):
                            out=Counter()
                            for branch,g in enumerate(groups):
                                if (branch//2 if pos==0 else branch%2)==value:out.update(g)
                            return out
                        matches.append(aggregate(ga)==aggregate(gb))
                    assert all(matches)
                    row['states'][sn]=dict(parent_marginal_identical=True,joint_cells_identical=ga==gb,
                          differing_branch_cells=sum(ga[k].get(y,0)!=gb[k].get(y,0) for k in range(4) for y in set(ga[k])|set(gb[k])))
                marginals.append(row)
    # Older independently fitted trees: do not add their costs to the route model.
    tm=read(TREE/'MODEL_LOCK.json');tp=read(TREE/'PREDICTIONS.json')
    tc={'TRUE':codes['TRUE'],'SHUFFLE':{int(c):codes['TRUE'][v] for c,v in tm['shuffle_mapping'].items()}}
    tree_info={}
    for name,t in tm['trees'].items():
        nb=nodes(t);ls=leaf_nodes(t)
        assert all(predict(t,e['h'],tc[name])==e['predictions'][name] for e in tp)
        paths=[[(b//58,b%58,v) for b,v in x['path']] for x in ls]
        tree_info[name]=dict(internal_nodes=len(nb),unique_nodes=len(set(nb)),leaves=len(ls),node_bits=nb,
                             predicates=[[b//58,b%58] for b in nb],leaf_paths=paths,
                             labels=sorted({x['label'] for x in ls}),predictions_verified=len(tp))
    usedbits=sorted({b for n,ids in selected_ids.items() if n=='TRUE' for j in ids if j>=0 for b in pairs[j]}|{b%58 for b in nodes(tm['trees']['TRUE'])})
    result=dict(verdict='SHARED_PREDICATES_EXIST_NOT_STRUCTURAL_SPEED_PROOF',candidate_source='64 preset pairs, learned selection and full-output counts',
        bank=bank,selected={n:sorted(s) for n,s in selected_ids.items()},inference_path=totals,by_gate=details,
        selected_shared_marginals=marginals,tree=tree_info,bit_roles={str(b):role_description(b) for b in usedbits},
        bank_addresses_verified=token_checks,trace_predictions_verified=refchecks,max_trace_probability_error=maxerr,
        canonical_characters_verified=len(codes['TRUE']),test_hh_events=test_hh,warm_hh_events=warm_hh,
        notes=['Counts are not time or power measurements.','No counter merging, new training, new predictions, or BPC changes.',
               'Gate+selected optimization is inference-only hypothetical; original training already reuses candidate0 gate.'])
    locks=read(HERE/'LOCK.json')
    assert all(sha(p)==v for p,v in locks['protected'].items())
    dump('RESULT.json',result)
    print(json.dumps({k:result[k] for k in ('verdict','bank','selected','inference_path','selected_shared_marginals','bank_addresses_verified','max_trace_probability_error')},ensure_ascii=False))

if __name__=='__main__':main()
