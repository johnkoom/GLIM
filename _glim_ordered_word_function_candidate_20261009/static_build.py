"""AST/compile and named evidence hashes only; no core import or corpus parse."""
import ast,json,hashlib,time
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
sources=sorted(H.glob('*.py'));parsed=[]
for p in sources:
    tree=ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p));compile(tree,str(p),'exec');parsed.append(str(p))
paths=list(sources)+[H/'PREPARATION.md']
for rel in ('GLIM_DEFAULT_GOAL.md','_glim_recurrent_transition_execution_20261008/DECISION_RESULT.json',
 '_glim_recurrent_transition_execution_20261008/DIAGNOSTIC.json','_glim_recurrent_transition_execution_20261008/RUN_CLOSURE.json',
 '_glim_conditional_templates_b85_20261004/core.py','_glim_relative_rules_b86_20261004/core.py',
 '_glim_relative_rules_b86r_20261004/core.py','_glim_bit_relation_credit_b87_20261004/core.py',
 '_glim_bit_relation_credit_b87_20261004/CONTRACT.md','_glim_joint_role_stage_b135_20261007/core.py',
 'GLIM_학습비트분기_관계공유_B26_CPU결과_2026-10-01.md',
 'GLIM4_P_CONTINUOUS_SEARCH_CYCLE15_PROGRAM_SEARCH_REDUCTION_2026-08-29.md',
 'GLIM4_01_DHBA_ONE_EXPERIMENT_CONTRACT_2026-08-26.md',
 'GLIM4_01_POST_DHBA_NONMONOTONE_STATE_TRILEMMA_2026-08-26.md',
 '_glim_conditional_fields_b114_20261006/CODEC.json','_glim_witness_conditions_b119_20261007/PERMUTATION.json'):
    paths.append(ROOT/rel)
entries=[]
for p in paths:
    assert p.is_file(),p
    entries.append({'path':str(p),'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
elapsed=time.perf_counter()-start;assert elapsed<10
out={'verdict':'PASS_STATIC_SOURCE_BUILD_ONLY','parsed_sources':parsed,'files':entries,
  'dynamic_imports':0,'learner_fits':0,'numerical_core_checks':0,'corpus_parses':0,
  'seconds':elapsed,'peak_memory_measured':False,'runtime_correctness_proved':False,'natural_quality_proved':False}
data=(json.dumps(out,indent=2)+'\n').encode('utf-8');assert len(data)<=1024**2
target=H/'STATIC_BUILD.json';assert not target.exists();target.write_bytes(data)
print(json.dumps({'sources':len(sources),'evidence_files':len(entries),'seconds':elapsed}))
