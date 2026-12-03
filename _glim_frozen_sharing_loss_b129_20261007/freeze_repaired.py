import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={}
for row in load(H/'LOCK.json')['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
for p in sorted(H.iterdir()):
    if not p.is_file() or p.name=='LOCK_REPAIR.json':continue
    if p.suffix in ('.py','.md'):
        s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
        if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p.resolve())]=sha(p)
w=load(H/'WATCH_01_run.json');assert w['exit_code']==1 and w['stopped_for'] is None and w['seconds']<20
out={'schema':'glim.b129.repaired-lock.v1','repair':'Numerical equality guard and pending audit state only; frozen comparisons/counts unchanged',
    'limits':load(H/'LOCK.json')['limits'],'files':[{'path':p,'sha256':v} for p,v in sorted(files.items())],
    'prior_diagnostic_child_attempts':1,'prior_failed_seconds':w['seconds'],'natural_model_fits':0}
p=H/'LOCK_REPAIR.json';assert not p.exists();p.write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'prior_failed_seconds':w['seconds'],'remaining_main_seconds':20-w['seconds']}))
