"""AST/compile and named byte hashes only. No candidate import or corpus parse."""
import ast
import hashlib
import json
import time
import sys
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
assert hashlib.sha256((ROOT/'GLIM_DEFAULT_GOAL.md').read_bytes()).hexdigest()=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
prior=ROOT/'_glim_ordered_word_function_candidate_20261009'/'CLOSURE.json'
for entry in json.loads(prior.read_text(encoding='utf-8-sig'))['files']:
    assert hashlib.sha256(Path(entry['path']).read_bytes()).hexdigest()==entry['sha256'],entry['path']
sources=sorted(H.glob('*.py'));parsed=[]
for path in sources:
    tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path))
    compile(tree,str(path),'exec');parsed.append(str(path))
paths=list(sources)+[H/'PREPARATION.md',prior,ROOT/'GLIM_DEFAULT_GOAL.md',
    ROOT/'_glim_recurrent_transition_execution_20261008'/'RUN_CLOSURE.json',
    ROOT/'_glim_parent_excluded_credit_b128_20261007'/'run.py',
    ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PARENT_FITS.json',
    ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json',
    ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json',
    ROOT/'_glim_conditional_fields_b114_20261006'/'core.py',
    ROOT/'_glim_joint_role_stage_b135_20261007'/'core.py']
for doc in (0,9,13,24,28,32):
    paths.append(ROOT/'_glim_parent_excluded_credit_b128_20261007'/('PARENT_EXCLUDE_'+str(doc)+'.json'))
entries=[]
for path in paths:
    assert path.is_file(),path
    entries.append({'path':str(path),'bytes':path.stat().st_size,
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
elapsed=time.perf_counter()-start;assert elapsed<10,'STATIC_WALL_CAP'
out={'verdict':'PASS_STATIC_SOURCE_BUILD_ONLY','parsed_sources':parsed,'files':entries,
     'seconds':elapsed,'wall_cap_seconds':10,'output_cap_bytes':1024**2,
     'learner_fits':0,'dynamic_candidate_imports':0,'corpus_parses':0,
     'numerical_checks':0,'natural_probabilities_scored':0,
     'parent_parameters_parsed':0,'parent_files_byte_hashed_only':True,
     'peak_memory_measured':False,'runtime_correctness_proved':False,
     'quality_proved':False,'prior_preparation_closure_preserved':True}
encoded=(json.dumps(out,ensure_ascii=False,indent=2)+'\n').encode('utf-8')
assert len(encoded)<=1024**2
name=sys.argv[1] if len(sys.argv)==2 else 'STATIC_BUILD.json'
assert name in ('STATIC_BUILD.json','STATIC_BUILD_POST_REVIEW.json')
target=H/name;assert not target.exists();target.write_bytes(encoded)
print(json.dumps({'sources':len(sources),'named_files':len(entries),'seconds':elapsed,
    'natural_fits':0,'numerical_checks':0}))
