"""Freeze static language, contract, code, and inherited closed evidence."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={};old=ROOT/'_glim_factored_relation_write_b131_20261007'
for name in ('LOCK.json','CLOSURE.json'):
    p=old/name
    for x in load(p)['files']:assert sha(x['path'])==x['sha256'],x['path'];files[x['path']]=x['sha256']
    files[str(p)]=sha(p)
assert load(old/'AUDIT.json')['status']=='PASS' and load(old/'DECISION.json')['analysis_status']=='COMPLETE_FACTORED_RELATION_WRITE_DIAGNOSIS'
for p in sorted(H.iterdir()):
    assert p.is_file()
    if p.suffix in ('.py','.md'):
        s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
        if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
assert not(H/'LOCK.json').exists() and not(H/'RESULT.json').exists()
out={'schema':'glim.b132.lock.v1','authorization':'Active GOAL bounded input-output subset rule diagnosis',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,'artifact_bytes':64*1024**2,
    'proposals_total':3315,'new_parent_fits':0,'learning_paths':4},'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],
    'natural_runs_before_lock':0}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'language_syntax':'PASS','natural_runs':0}))
