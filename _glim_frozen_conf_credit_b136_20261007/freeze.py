import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;PRIOR=ROOT/'_glim_joint_role_stage_b135_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={}
for name in ('LOCK.json','CLOSURE.json'):
    p=PRIOR/name
    for x in load(p)['files']:assert sha(x['path'])==x['sha256'],x['path'];files[x['path']]=x['sha256']
    files[str(p)]=sha(p)
assert load(PRIOR/'DECISION.json')['unit_execution_status']=='COMPLETE'
for folder in ('_glim_frozen_sharing_loss_b129_20261007','_glim_mean_confidence_b130_20261007'):
    for name in ('CONTRACT.md','DECISION.json'):
        p=ROOT/folder/name;assert p.is_file();files[str(p)]=sha(p)
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
assert {p.name for p in H.iterdir()}=={'CONTRACT.md','core.py','run.py','audit.py','reference.py','watch.py','freeze.py','REDTEAM_PREEXEC.md'}
for p in H.iterdir():
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
out={'schema':'glim.b136.lock.v1','limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,
    'memory_bytes':268435456,'artifact_bytes':67108864,'natural_symbols':20694,'CONF_eligible':1999,
    'frozen_probability_columns':6,'new_condition_searches':0,'new_field_selections':0,'new_adoptions':0},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0,'new_B_states_before_lock':0}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0}))
