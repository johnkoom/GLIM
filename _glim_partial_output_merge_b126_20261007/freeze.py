"""Lock contract and current source lineage before any natural run."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={}
old=ROOT/'_glim_relation_group_merge_b125_20261007'
for name in ('LOCK.json','CLOSURE.json'):
    p=old/name
    for row in load(p)['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
    files[str(p)]=sha(p)
extra=[ROOT/'GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_AUDIT.py',ROOT/'_glim_field_credit_b105_20261005'/'core.py',
    ROOT/'_glim_exact_learning_b106_20261006'/'core.py',ROOT/'_glim_node_credit_b117_20261006'/'core.py',
    ROOT/'GLIM_부품관계_B107_완결품질과다음방향_결과_2026-10-06.md']
for p in sorted(H.iterdir()):
    if p.suffix not in ('.py','.md','.in'):continue
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    extra.append(p)
for p in extra:files[str(p.resolve())]=sha(p)
out={'schema':'glim.b126.lock.v1','authorization':'Active GOAL bounded single conditional-output sharing question; no capped restart',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,'artifact_bytes':64*1024**2,'pair_evaluations_per_kind_field':729,'pair_evaluations_total':6561},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0}))
