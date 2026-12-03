import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={};old=ROOT/'_glim_parent_excluded_credit_b128_20261007'
for name in ('LOCK.json','CLOSURE.json'):
    p=old/name
    for row in load(p)['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
    files[str(p)]=sha(p)
files[str(old/'PROVENANCE_CORRECTION.json')]=sha(old/'PROVENANCE_CORRECTION.json')
for p in sorted(H.iterdir()):
    if p.suffix not in ('.py','.md'):continue
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p.resolve())]=sha(p)
out={'schema':'glim.b129.lock.v1','limits':{'main_seconds':20,'audit_seconds':20,'total_child_seconds':40,'memory_bytes':256*1024**2,'artifact_bytes':32*1024**2},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0,'new_fits':0,'new_models':0}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','new_fits':0}))
