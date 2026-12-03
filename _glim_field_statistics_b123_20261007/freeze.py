"""Syntax/language validation and immutable source contract, before fixed fixture run."""
import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
watch=H/'watch.py';assert not watch.exists();watch.write_bytes((ROOT/'_glim_cover_learning_b121_20261007'/'watch.py').read_bytes())
paths=list(H.glob('*.py'))+list(H.glob('*.md'))
for p in paths:
    s=p.read_text(encoding='utf-8-sig')
    assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
paths.extend([ROOT/'GLIM_DEFAULT_GOAL.md',ROOT/'glim_encoder.py',
    ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json',ROOT/'_glim_joint_mask_growth_b122_20261007'/'LOCK.json',
    ROOT/'_glim_joint_mask_growth_b122_20261007'/'DECISION.json',ROOT/'_glim_joint_mask_growth_b122_20261007'/'COST.json',
    ROOT/'GLIM_공동관계_비트집계_CPU결과_2026-09-09.md',ROOT/'GLIM_후보별_공동문맥_B100_부분학습과_연산공유검산_2026-10-05.md',
    ROOT/'_glim_count_function_dag_b75_20261003'/'CONTRACT.md',ROOT/'_glim_count_function_dag_b75_20261003'/'RESULT.json',
    Path('C:/Users/kenlu/.codex/skills/glim-experiment/SKILL.md')])
old=json.loads((ROOT/'_glim_joint_mask_growth_b122_20261007'/'LOCK.json').read_text(encoding='utf-8'))
for row in old['files']:assert sha(row['path'])==row['sha256'],row['path']
out={'schema':'glim.b123.lock.v1','execution_before_lock':0,
    'user_authorization':'Active GLIM GOAL scoped synthetic exact cost diagnostic; no B122 natural restart',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,
        'artifact_bytes':64*1024**2,'fixed_rows':4096,'fixed_queries':576,'technical_repetitions':3},
    'files':[{'path':str(p.resolve()),'sha256':sha(p)} for p in sorted(set(paths))]}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'locked_files':len(out['files']),'syntax_language_checks':'PASS','experiment_runs':0}))
