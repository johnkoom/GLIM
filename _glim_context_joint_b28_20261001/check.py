"""Read-only B28 mechanism identity, baseline regression and input collision audit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
import importlib.util,json
from collections import defaultdict
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
sp=importlib.util.spec_from_file_location('b26_input',ROOT/'_glim_bit_mask_tree_b26_20261001/run.py')
old=importlib.util.module_from_spec(sp); sp.loader.exec_module(old)

def main():
    lock=json.loads((HERE/'POST_LOCK.json').read_text(encoding='utf8'))
    assert all(old.sha(Path(e['path']))==e['sha256'] for e in lock['files'])
    r=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); m=json.loads((HERE/'MODEL.json').read_text(encoding='utf8'))
    past=json.loads((ROOT/'_glim_bit_mask_tree_b26_20261001/RESULT.json').read_text(encoding='utf8'))
    assert past['metadata']==r['metadata']
    def signature(name):
        model=m[name]
        return [(n['id'],n['n'],n['depth'],None if n['features'] is None else [model['features'][f] for f in n['features']],n.get('children')) for n in model['nodes']]
    assert signature('TRUE_SINGLE')==signature('TRUE_JOINT')
    with np.load(HERE/'TABLES.npz',allow_pickle=False) as tables:
        for n in m['TRUE_SINGLE']['nodes']:
            if n['id'] and n['features'] is None:
                for field in ('address','total','key','count'):
                    assert np.array_equal(tables['TRUE_SINGLE_'+str(n['id'])+'_'+field],tables['TRUE_JOINT_'+str(n['id'])+'_'+field])
    assert r['gate']['TRUE_SINGLE']==r['gate']['TRUE_JOINT'] and r['metrics']['TRUE_SINGLE']==r['metrics']['TRUE_JOINT']
    data,words,meta=old.dataset(); assert meta==r['metadata']
    seen=set().union(*(set(d['completed_word_ids']) for d in meta['documents'] if d['part']==0))
    book=old.codebooks()['TRUE']; shape={}; groups=defaultdict(list); anagrams=defaultdict(list)
    for wi in seen:
        value=0
        for c in words[wi]: value|=book[ord(c)-0xac00]
        key=(len(words[wi]),value); shape[wi]=key; groups[key].append(wi)
        anagrams[''.join(sorted(words[wi]))].append(wi)
    collided={wi for members in groups.values() if len(members)>1 for wi in members}
    rows=np.flatnonzero((data['part']==0)&(data['q']>=0))
    occurrences=[int(wi) for name in ('a','b') for wi in data[name][rows]]
    all_shape_conflicts=sum(wi in collided for wi in occurrences)
    def ordered(s):
        value=0
        for c in s: value=(value<<58)|book[ord(c)-0xac00]
        return value
    def summary(s):
        value=0
        for c in s: value|=book[ord(c)-0xac00]
        return value
    assert summary('가나다')==summary('다나가') and ordered('가나다')!=ordered('다나가')
    out={'status':'PASS','thread_env_before_numpy_import':{k:os.environ[k] for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS')},
         'same_TRUE_SINGLE_JOINT_program_counts_gate_metrics':True,
         'actual_joint_nodes':{k:v['selected_joint_nodes'] for k,v in r['tree_storage'].items()},
         'same_B26_B28_input_partition':True,
         'baseline_regression_bpc':{'B28_BASE_minus_B26_BASE':r['metrics']['BASE']['bpc']-past['metrics']['BASE']['bpc'],
                                    'B28_TRUE_JOINT_minus_B26_RECENT':r['metrics']['TRUE_JOINT']['bpc']-past['metrics']['RECENT']['bpc']},
         'GROW_OR_plus_exact_length_collision':{'word_values':len(seen),'unique_shapes':len(groups),
             'collided_word_values':len(collided),'collided_shape_groups':sum(len(v)>1 for v in groups.values()),
             'active_source_occurrences':len(occurrences),'occurrences_with_collision':all_shape_conflicts,
             'occurrence_collision_fraction':all_shape_conflicts/len(occurrences),
             'same_letter_multiset_different_order_groups':sum(len(v)>1 for v in anagrams.values())},
         'manufactured_order_counterexample':'equal OR and length, different ordered canonical bit program',
         'claim_boundary':'representation collision and baseline regression, not proof of sole natural failure cause'}
    (HERE/'POSTCHECK.json').write_text(json.dumps(out,indent=2),encoding='utf8'); print(json.dumps(out))

if __name__=='__main__': main()
