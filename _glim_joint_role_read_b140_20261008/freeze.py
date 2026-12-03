from pathlib import Path
import ast,hashlib,json
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
files={};previous=ROOT/'_glim_relative_role_b139_20261008'
for name in ('LOCK.json','CLOSURE.json'):
    p=previous/name
    for e in load(p)['files']:
        assert sha(e['path'])==e['sha256'],e['path'];files[e['path']]=e['sha256']
    files[str(p)]=sha(p)
for p in H.iterdir():
    assert p.is_file()
    if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    files[str(p)]=sha(p)
for p in [ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',Path(r'C:\Users\kenlu\.codex\skills\glim-experiment\SKILL.md'),
          ROOT/'GLIM_다중역할후보_oracle상한_B19_CPU결과_2026-09-30.md',
          ROOT/'GLIM_관측전_역할상태_B12_B13b_CPU결과_2026-09-30.md',
          ROOT/'GLIM4_02_UNCERTAINTY_TRANSPORTED_RELATION_FILTER_PRE_EXPERIMENT_REDUCTION_2026-08-27.md',
          ROOT/'GLIM4_P_CONTINUOUS_SEARCH_CYCLE203_RPPER_POSTERIOR_CLASS_NONCONGRUENCE_2026-08-30.md',
          ROOT/'GLIM_GACTM_CTW_판정.md',ROOT/'_glim_node_credit_b117_20261006'/'core.py']:
    files[str(p)]=sha(p)
lock={'schema':'glim.b140.lock.v1','question':'Causal joint parent-role evidence for unknown source addresses, including full legal raw probabilities.',
      'limits':{'main_seconds':15,'audit_seconds':15,'total_child_seconds':30,'memory_bytes':268435456,'artifact_bytes':67108864},
      'new_source_global_fits':0,'common_parent_fits':1,'synthetic_documents':2304,'natural_runs':0,
      'files':[{'path':p,'sha256':v} for p,v in sorted(files.items())]}
(H/'LOCK.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'natural_runs':0,'quality_runs_before_lock':0}))
