"""Hash authority, inherited closures and the bounded joint-field diagnostic."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={};prior=ROOT/'_glim_role_output_b134_20261007'
for name in ('LOCK.json','CLOSURE.json'):
    p=prior/name
    for item in load(p)['files']:
        assert sha(item['path'])==item['sha256'],item['path'];files[item['path']]=item['sha256']
    files[str(p)]=sha(p)
assert load(prior/'DECISION.json')['unit_execution_status']=='COMPLETE'
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
assert {p.name for p in H.iterdir()}=={'CONTRACT.md','core.py','run.py','audit.py','reference.py','freeze.py','watch.py','REDTEAM_PREEXEC.md'}
for p in sorted(H.iterdir()):
    assert p.is_file()
    if p.suffix in ('.py','.md'):
        s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in s),p
        if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
out={'schema':'glim.b135.lock.v1','limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,
    'memory_bytes':256*1024**2,'artifact_bytes':64*1024**2,'natural_symbols':44734,'synthetic_role_examples':192,
    'natural_split_evaluations':10400,'synthetic_split_evaluations':8320,'natural_field_loss_evaluations':83220,'synthetic_field_loss_evaluations':66576},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0,'synthetic_runs_before_lock':0}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'language_syntax':'PASS','natural_runs':0,'synthetic_runs':0}))
