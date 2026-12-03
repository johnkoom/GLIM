from pathlib import Path
import ast, hashlib, json
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'LOCK.json').exists() and not (H/'RESULT.json').exists()
previous=ROOT/'_glim_shared_predicate_read_b138_20261008'
files={}
for name in ('LOCK.json','CLOSURE.json'):
    p=previous/name
    for e in load(p)['files']:
        assert sha(e['path'])==e['sha256'],e['path']
        files[e['path']]=e['sha256']
    files[str(p)]=sha(p)
for p in H.iterdir():
    assert p.is_file()
    if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
    files[str(p)]=sha(p)
for p in (ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md',Path(r'C:\Users\kenlu\.codex\skills\glim-experiment\SKILL.md')):
    files[str(p)]=sha(p)
lineage = [
    ROOT/'_glim_conditional_templates_b85_20261004'/'core.py',
    ROOT/'_glim_relative_rules_b86_20261004'/'core.py',
    ROOT/'_glim_relative_rules_b86r_20261004'/'core.py',
    ROOT/'_glim_bit_relation_credit_b87_20261004'/'core.py',
    ROOT/'_glim_factored_relation_write_b131_20261007'/'core.py',
    ROOT/'_glim_subset_relation_b132_20261007'/'core.py',
    ROOT/'GLIM3_254A_CONTRASTIVE_BALANCED_BINARY_CODE_EXTERNAL5.py',
    ROOT/'GLIM4_01_BIT_ANALOGICAL_TRANSPORT_LOCAL.py',
    ROOT/'GLIM4_P_RPC_SPARSE_LOG_ODDS_LINEAGE_AUDIT_2026-08-31.md',
]
for p in lineage:files[str(p)]=sha(p)
lock={'schema':'glim.b139.lock.v1','question':'Relative likelihood changes role membership, not only fixed theta or a constant loss offset.',
      'limits':{'main_seconds':15,'audit_seconds':15,'total_child_seconds':30,'memory_bytes':268435456,'artifact_bytes':67108864,'fits':210},
      'natural_runs':0,'B_scored':False,'files':[{'path':p,'sha256':v} for p,v in sorted(files.items())]}
(H/'LOCK.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'natural_runs':0,'fits_before_lock':0}))
