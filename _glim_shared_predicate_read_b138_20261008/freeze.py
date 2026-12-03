"""Freeze source, failed-unit evidence and the unchanged learned model."""
import ast,json,hashlib
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;PREV=ROOT/'_glim_output_node_role_b137_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert load(PREV/'DECISION.json')['unit_execution_status']=='TERMINAL_TIME_LIMIT_WITH_PARTIAL_AUDIT'
assert not (PREV/'RESULT.json').exists() and not (PREV/'PREDICTIONS.npz').exists()
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
files={}
for name in ('LOCK.json','CLOSURE.json'):
    p=PREV/name
    for x in load(p)['files']:assert sha(x['path'])==x['sha256'],x['path'];files[x['path']]=x['sha256']
    files[str(p)]=sha(p)
assert sha(PREV/'MODEL.json')==load(PREV/'MODEL_FREEZE.json')['model_sha256']
expected={'CONTRACT.md','core.py','run.py','audit.py','reference.py','watch.py','freeze.py','REDTEAM_PREEXEC.md'}
assert {p.name for p in H.iterdir()}==expected
for p in H.iterdir():
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in s)
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
out={'schema':'glim.b138.lock.v1','source_model_sha256':sha(PREV/'MODEL.json'),
    'unchanged_model_components':['predicates','kind','trees','leaf_fields','leaf_counts','C_addresses','tau64','mixture0.5','quality_gate'],
    'B137_terminal_status_preserved':True,'B137_main_reruns':0,'CONF_score_continuation_with_additional_budget':True,
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':268435456,'artifact_bytes':67108864,
        'new_learning_fits':0,'B_scored':False,'new_adoptions':0,'CONF_all_symbols':10026,'bench_rows':32,'bench_repeats':3},
    'natural_runs_before_lock':0,'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())]}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0,'model_sha256':out['source_model_sha256']}))
