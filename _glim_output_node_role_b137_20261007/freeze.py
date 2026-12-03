"""Freeze inherited evidence, closest forest lineage and new bounded sources."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent;PRIOR=ROOT/'_glim_frozen_conf_credit_b136_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={}
revision=load(ROOT/'GLIM_GOAL_REVISION_2026-10-08.json');goal=revision['goal']
live_goal=Path(goal['path']);historical_goal=Path(goal['previous_snapshot_path'])
assert live_goal==ROOT/'GLIM_DEFAULT_GOAL.md'
assert historical_goal==ROOT/'GLIM_DEFAULT_GOAL.before-20261008-research-pace.md'
assert goal['previous_sha256']=='8d75d624afbe51031671e8c171da61a6d3dc77c60b1883bf424162c107d2911a'
assert goal['sha256']=='9162b4bdc289c49d48a775c9471ae0fab91e49f0a2db5a60c1ed957f610b2a8d'
assert sha(live_goal)==goal['sha256'] and sha(historical_goal)==goal['previous_sha256']
historical_goal_refs=[]
for name in ('LOCK.json','CLOSURE.json'):
    p=PRIOR/name
    for x in load(p)['files']:
        target=Path(x['path'])
        if target==live_goal:
            assert x['sha256']==goal['previous_sha256']
            historical_goal_refs.append({'manifest':str(p),'original_path':str(target),'sha256':x['sha256'],'snapshot_path':str(historical_goal)})
            target=historical_goal
        assert sha(target)==x['sha256'],str(target);files[str(target)]=x['sha256']
    files[str(p)]=sha(p)
assert len(historical_goal_refs)==1
for name in ('GLIM_DEFAULT_GOAL.md','GLIM_GOAL_REVISION_2026-10-08.json'):
    p=ROOT/name;files[str(p)]=sha(p)
assert load(PRIOR/'DECISION.json')['unit_execution_status']=='COMPLETE'
for name in ('GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_LOCAL.py','GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_사전설계.md',
    'GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SCALE_1M.json','GLIM4_01_NODE_CONDITIONAL_BIT_FOREST_SCALE_400K.json',
    'GLIM4_01_COMPONENT_FACTOR_OUTPUT_RESIDUAL_AUDIT.py','GLIM4_01_HIERARCHICAL_COMPONENT_PREFIX_INDUCTION_1M.json',
    'GLIM_최근실험과_과거계보_중복검토_2026-10-07.md'):
    p=ROOT/name;assert p.is_file();files[str(p)]=sha(p)
for folder in ('_glim_prefix_use_b115_20261006','_glim_subset_relation_b132_20261007'):
    for name in ('CONTRACT.md','DECISION.json','core.py'):
        p=ROOT/folder/name;assert p.is_file();files[str(p)]=sha(p)
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
expected={'CONTRACT.md','MATH.md','core.py','run.py','audit.py','reference.py','watch.py','freeze.py','REDTEAM_PREEXEC.md'}
assert {p.name for p in H.iterdir()}==expected
for p in H.iterdir():
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    files[str(p)]=sha(p)
out={'schema':'glim.b137.lock.v1','limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,
    'memory_bytes':268435456,'artifact_bytes':67108864,'natural_symbols':20694,'CONF_all_symbols':10026,
    'natural_fit_units':77,'split_evaluations':160160,'field_loss_evaluations':1281588,
    'new_parent_fits':0,'new_adoptions':0,'B_scored':False},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0}
out['approved_goal_revision']={'date':'2026-10-08','historical_goal_references':historical_goal_refs,'current_goal_path':str(live_goal),'current_goal_sha256':goal['sha256'],'historical_manifests_modified':False}
(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0}))
