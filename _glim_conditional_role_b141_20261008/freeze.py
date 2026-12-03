import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists();files={}
prior=ROOT/'_glim_joint_role_read_b140_20261008'
for n in ('LOCK.json','CLOSURE.json'):
    p=prior/n
    for e in load(p)['files']:
        assert sha(e['path'])==e['sha256'],e['path'];files[e['path']]=e['sha256']
    files[str(p)]=sha(p)
for p in H.iterdir():
    assert p.is_file()
    if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'),filename=str(p))
    files[str(p)]=sha(p)
for p in [ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',Path(r'C:\Users\kenlu\.codex\skills\glim-experiment\SKILL.md'),
          ROOT/'_glim_bit_relation_credit_b87_20261004'/'core.py',ROOT/'_glim_relative_rules_b86r_20261004'/'core.py']:
    files[str(p)]=sha(p)
lock={'schema':'glim.b141.lock.v1','limits':{'main_seconds':15,'audit_seconds':15,'total_child_seconds':30,
      'memory_bytes':268435456,'artifact_bytes':67108864,'training_optimizations':310,'fixture_optimizations':12},
      'synthetic_development_replay_previously_exposed':True,'provided_parents':False,'inherited_theta':False,'natural_runs':0,
      'files':[{'path':p,'sha256':v} for p,v in sorted(files.items())]}
(H/'LOCK.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'quality_runs_before_lock':0,'natural_runs':0}))
