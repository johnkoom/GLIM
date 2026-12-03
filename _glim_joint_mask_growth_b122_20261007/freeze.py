"""Validate source syntax and freeze the bounded contract before corpus execution."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
old=json.loads((ROOT/'_glim_cover_learning_b121_20261007'/'LOCK.json').read_text(encoding='utf-8'))
files={r['path']:r['sha256'] for r in old['files']}
for p,h in files.items():assert sha(p)==h,p
extra=[ROOT/'_glim_cover_learning_b121_20261007'/'LOCK.json',ROOT/'_glim_witness_conditions_b119_20261007'/'CONFIRMATION.json',
    ROOT/'_glim_bit_mask_tree_b26_20261001'/'run.py',Path('C:/Users/kenlu/.codex/skills/glim-experiment/SKILL.md')]
for p in sorted(H.iterdir()):
    if p.suffix not in ('.py','.md'):continue
    s=p.read_text(encoding='utf-8');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    extra.append(p)
for p in extra:files[str(p.resolve())]=sha(p)
out={'schema':'glim.b122.lock.v1','user_authorization':'Active overlap-aware GOAL scoped CPU continuation',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,
        'artifact_bytes':64*1024**2,'proposal_attempts_upper':1434,'beam_roots':2,'max_literals':2},
    'main_runs_before_lock':0,'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())]}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'locked_files':len(files),'syntax_language_checks':'PASS','main_runs':0}))
