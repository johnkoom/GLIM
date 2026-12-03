from pathlib import Path
import json,hashlib

H=Path(__file__).resolve().parent
source=H.parent/'_glim_factored_relation_register_candidate_20261009'
draft=H.parent/'_glim_factored_register_diagnostic_20261009'
assert not (H/'START.json').exists()
for name in ('bank.py','core.py','features.py','learner.py'):
    (H/name).write_bytes((source/name).read_bytes())
original=(draft/'diagnostic.py').read_text(encoding='utf-8-sig')
marker='# First program and parent remain fixed; only memory fit calls follow.'
assert original.count(marker)==1
prefix=original.split(marker)[0]
append=r'''
import itertools
from core import walk
tree=ast.parse((OLD/'diagnostic.py').read_text(encoding='utf-8-sig'))
definitions=[node for node in tree.body if isinstance(node,ast.FunctionDef) and node.name=='generate']
assert len(definitions)==1
scope={'itertools':itertools,'letters':metadata['letters'],'targets':metadata['targets'],
       'EOS':EOS,'HM':.9,'NONHAN':0x110000-2048+1-11172,'han':han,'encoder':GlyphBits(book,'TRUE')}
exec(compile(ast.Module(body=definitions,type_ignores=[]),'frozen_generator_definition','exec'),scope)
assert first['counts'][0]==[256]+[0]*18
assert first['counts'][1]==[128,64,64]+[0]*16
scenes=[]
for n in (4,6):
    document,offsets=scope['generate'](n,1)
    independent=groups(document,local)
    actual=walk([document],local)[0]
    assert independent==actual
    assert len(offsets)==2**n
    target_classes={document[index]['c'] for index in offsets}
    assert target_classes=={1,2}
    assert {actual[index] for index in offsets}=={0}
    assert all(first['counts'][actual[index]][document[index]['c']]==0 for index in offsets)
    scenes.append({'length':n,'rows':len(document),'targets':len(offsets),
                   'target_states':[0],'target_classes':sorted(target_classes)})
bound_cases=0;strict_cases=0;maximum_excess=0.
positive=[]
for c in (1,2):
    row={'c':c,'fixed_probability':.9/11172,'lexical_probability':.9/11172,
         'han_mass':.9,'tail':1/588,'prior_c':1/19}
    a=first['counts'][0]
    parent=bank.probability(row,a,None)
    for B in range(257):
        b=[0]*19;b[0]=B
        p=bank.probability(row,a,b)
        assert p<=parent
        if B>0:assert p<parent;strict_cases+=1
        bound_cases+=1;maximum_excess=max(maximum_excess,p-parent)
    impossible_under_old_counts=[0]*19;impossible_under_old_counts[c]=1
    p=bank.probability(row,a,impossible_under_old_counts)
    assert p>parent
    positive.append({'c':c,'raw_parent':parent,'raw_with_external_support':p,
                     'not_a_valid_subdivision_of_old_parent':True})
assert all(audit[k]<=1e-12 for k in ('max_probability_error','NONE_first_model_error',
    'CONST_COPY_error','beta_squared_error','normalization_error'))
assert audit['max_credit_error_bits']<=1e-9 and audit['max_frozen_nll_error_bits']<=1e-9
certificate={'verdict':'MECHANISM_REFUTED_IN_FIXED_PARENT_SUPPORT_SCOPE','scenes':scenes,
    'actual_parent_counts':first['counts'],'bound_cases':bound_cases,'strict_cases':strict_cases,
    'maximum_raw_probability_excess':maximum_excess,'positive_fixture':positive,
    'all_memory_partitions_covered_by_proof_not_program_enumeration':True,
    'full_quality_learning_run_not_executed':True,'old_draft_unchanged':True}
write('SUPPORT_CERTIFICATE.json',certificate)
result={'scientific_verdict':certificate['verdict'],'component_audit_passed':True,
    'memory_fit_calls':0,'first_fit_calls':0,'candidate_search_calls':0,
    'component_credit_calls':4,'component_count_refits':4,'targets_checked':sum(s['targets'] for s in scenes),
    'memory_fits_avoided':4,'old_maximum_search_calls_avoided':1655,
    'natural_reads':0,'natural_quality_proved':False,'native_exclusive_claim':False,
    'whole_lm_cost_measured':False,'whole_goal_achieved':False,
    'next_action':'CLOSE_SUBDIVISION_READ_AND_REQUIRE_CROSS_LOCAL_RELATION_RESPONSE',
    'seconds_child_internal':time.perf_counter()-t0}
write('RESULT.json',result)
print(json.dumps(result))
'''
(H/'diagnostic.py').write_text(prefix+append,encoding='utf-8')
manifest={'copied_source_directory':str(source),'component_prefix_source':str(draft/'diagnostic.py'),
          'prefix_cut_marker':marker,'source_sha256':hashlib.sha256((draft/'diagnostic.py').read_bytes()).hexdigest(),
          'draft_contract_sha256':hashlib.sha256((draft/'CONTRACT.md').read_bytes()).hexdigest(),
          'fit_block_removed':True}
(H/'PREPARATION.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
print(json.dumps(manifest))
