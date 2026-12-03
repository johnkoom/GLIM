"""AST/compile only; preserve both predecessor closures and fixture source hashes."""
import ast
import hashlib
import json
import time
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parent;start=time.perf_counter()
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(ROOT/'GLIM_DEFAULT_GOAL.md')=='827ac251b17928ec14df16370f4fb75c34bd30ac83432fe45ca8def35499c221'
predecessors=[]
for name in ('_glim_ordered_word_function_candidate_20261009','_glim_ordered_word_function_integration_20261009'):
    path=ROOT/name/'CLOSURE.json';predecessors.append(path)
    for entry in json.loads(path.read_text(encoding='utf-8-sig'))['files']:
        assert sha(entry['path'])==entry['sha256'],entry['path']
frozen=json.loads((H/'COMPONENT_START.json').read_text(encoding='utf-8-sig'))['files']
for entry in frozen:
    path=Path(entry['path'])
    if path.name=='run.py':path=H/'run_at_component_check.txt'
    assert sha(path)==entry['sha256'],path
sources=sorted(H.glob('*.py'));parsed=[]
for path in sources:
    tree=ast.parse(path.read_text(encoding='utf-8-sig'),filename=str(path));compile(tree,str(path),'exec')
    parsed.append(str(path))
paths=list(sources)+predecessors+[ROOT/'GLIM_DEFAULT_GOAL.md',H/'PREPARATION.md',H/'COMPONENT_CONTRACT.md',
    H/'COMPONENT_START.json',H/'COMPONENT_RESULT.json',H/'COMPONENT_WATCH.json',H/'run_at_component_check.txt',
    ROOT/'_glim_recurrent_transition_execution_20261008'/'DECISION_RESULT.json',
    ROOT/'_glim_parent_excluded_credit_b128_20261007'/'run.py',
    ROOT/'_glim_relation_group_merge_b125_20261007'/'core.py',
    ROOT/'_glim_factored_relation_write_b131_20261007'/'core.py',
    ROOT/'_glim_joint_role_stage_b135_20261007'/'core.py']
entries=[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in paths]
elapsed=time.perf_counter()-start;assert elapsed<10
output={'status':'PASS_STATIC_PIPELINE_BUILD_ONLY','sources':parsed,'files':entries,'seconds':elapsed,
    'dynamic_imports_by_this_build':0,'learner_fits':0,'corpus_parses':0,
    'component_checks_executed_separately':True,'natural_pipeline_executed':False,
    'source_predecessor_closures_preserved':True,'peak_memory_measured':False}
encoded=(json.dumps(output,ensure_ascii=False,indent=2)+'\n').encode('utf-8');assert len(encoded)<=1024**2
target=H/'STATIC_BUILD.json';assert not target.exists();target.write_bytes(encoded)
print(json.dumps({'sources':len(sources),'named_files':len(entries),'seconds':elapsed,'natural_fits':0}))
