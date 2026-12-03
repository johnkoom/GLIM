"""Freeze current completed evidence and new bounded diagnostic sources."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={};old=ROOT/'_glim_frozen_sharing_loss_b129_20261007'
for name in ('LOCK_REPAIR.json','CLOSURE.json'):
    p=old/name
    for row in load(p)['files']:assert sha(row['path'])==row['sha256'],row['path'];files[row['path']]=row['sha256']
    files[str(p)]=sha(p)
assert load(old/'DECISION.json')['analysis_status']=='COMPLETE_FROZEN_SHARING_LOSS_DIAGNOSIS'
assert load(old/'AUDIT.json')['status']=='PASS'
for p in [ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'GLIM_최근실험과_과거계보_중복검토_2026-10-07.md',
    ROOT/'GLIM_출력빈도함수_정확공유_B75_CPU결과_2026-10-03.md',
    ROOT/'GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_AUDIT.py',ROOT/'_glim_prefix_use_b115_20261006'/'core.py']:
    files[str(p)]=sha(p)
for p in sorted(H.iterdir()):
    assert p.is_file()
    if p.suffix in ('.py','.md'):
        s=p.read_text(encoding='utf-8-sig')
        assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
        if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
assert not(H/'LOCK.json').exists() and not(H/'RESULT.json').exists()
out={'schema':'glim.b130.lock.v1','authorization':'Active GOAL bounded mean/count-size mechanism diagnostic',
    'limits':{'main_seconds':20,'audit_seconds':20,'total_child_seconds':40,'memory_bytes':256*1024**2,
    'artifact_bytes':32*1024**2,'frozen_probability_policies':4,'dense_probabilities':134064,'new_fits':0},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'language_syntax':'PASS','natural_runs':0}))
