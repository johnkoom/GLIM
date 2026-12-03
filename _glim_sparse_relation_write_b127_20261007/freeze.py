import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
files={};old=ROOT/'_glim_partial_output_merge_b126_20261007'
for name in ('LOCK.json','CLOSURE.json'):
    p=old/name
    for row in load(p)['files']:assert sha(row['path'])==row['sha256'];files[row['path']]=row['sha256']
    files[str(p)]=sha(p)
extra=[ROOT/'_glim_prefix_use_b115_20261006'/'core.py',ROOT/'_glim_document_validated_predicate_b66_20261003'/'core.py',ROOT/'_glim_one_predicate_domains_b64_20261003'/'core.py',
    ROOT/'GLIM_새알고리즘_발명전_성공실패_영구감사_2026-08-27.md',ROOT/'GLIM_성공원리_귀납분석_RWKV에서_mLSTM까지_2026-08-18.md']
for p in sorted(H.iterdir()):
    if p.suffix not in ('.py','.md','.in'):continue
    s=p.read_text(encoding='utf-8-sig');assert not any('\u3400'<=x<='\u9fff' or '\u3040'<=x<='\u30ff' or x=='\u3002' for x in s),p
    if p.suffix=='.py':ast.parse(s,filename=str(p))
    extra.append(p)
for p in extra:files[str(p.resolve())]=sha(p)
out={'schema':'glim.b127.lock.v1','authorization':'Active GOAL bounded new sparse relation-state writes, no B126 reselection',
    'limits':{'main_seconds':30,'audit_seconds':30,'total_child_seconds':60,'memory_bytes':256*1024**2,'artifact_bytes':64*1024**2,'evaluations_total':13617},
    'files':[{'path':p,'sha256':h} for p,h in sorted(files.items())],'natural_runs_before_lock':0}
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'lock_files':len(files),'syntax_language':'PASS','natural_runs':0}))
