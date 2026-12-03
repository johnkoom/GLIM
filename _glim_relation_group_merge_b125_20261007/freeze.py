import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={}
for lock in (ROOT/'_glim_doc_excluded_growth_b124_20261007'/'LOCK.json',):
    for row in load(lock)['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
closure=load(ROOT/'_glim_doc_excluded_growth_b124_20261007'/'CLOSURE.json')
for row in closure['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
extra=[ROOT/'_glim_doc_excluded_growth_b124_20261007'/'CLOSURE.json',
    ROOT/'_glim_two_group_expressivity_b65_20261003'/'core.py',ROOT/'_glim_document_validated_predicate_b66_20261003'/'core.py',
    ROOT/'GLIM_학습비트분기_관계공유_B26_CPU결과_2026-10-01.md',ROOT/'GLIM_단일비트조건_공유범위학습_B64_CPU결과_2026-10-03.md',
    ROOT/'GLIM_두묶음_표현력대조_B65_CPU결과_2026-10-03.md',ROOT/'GLIM_문서제외검증_비트조건선택_B66_CPU결과_2026-10-03.md']
for p in sorted(H.iterdir()):
    if p.suffix not in ('.py','.md'):continue
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    extra.append(p)
for p in extra:files[str(p.resolve())]=sha(p)
out={'schema':'glim.b125.lock.v1','authorization':'Active GOAL bounded count-group discovery, not capped rerun or GPU expansion',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,'artifact_bytes':64*1024**2,'pair_evaluations_per_kind':729},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'main_runs_before_lock':0}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0}))
