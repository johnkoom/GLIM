"""Static parse and hash freeze only; no model execution."""
import ast,hashlib,json
from pathlib import Path
from datetime import datetime,timezone
H=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H/'LOCK.json').exists()
assert not list(H.glob('WATCH_*.json'))
for p in H.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
evidence=json.loads((H/'EVIDENCE.json').read_text(encoding='utf-8-sig'))
for e in evidence['files']:assert sha(e['path'])==e['sha256'],e['path']
names=['CONTRACT.md','REVIEW.md','EVIDENCE.json','AUTHORIZATION.json','DECISION.json','PROPOSAL_SNAPSHOT.json',
 'IMPLEMENTATION_SCOPE.md','core.py','run.py','audit.py','watch.py','prepare_freeze.py']
paths=[H/n for n in names]+[Path(e['path']) for e in evidence['files']]
paths+=[H.parent/'_glim_conditional_fields_b114_20261006'/'CODEC.json']
assert len(paths)==len(set(paths))
lock={'utc':datetime.now(timezone.utc).isoformat(),'scope':'One authorized synthetic component test only',
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in paths],
 'natural':False,'gpu':False,'phase_attempts':1,'total_seconds':60,'memory_bytes':256*1024**2}
(H/'LOCK.json').write_text(json.dumps(lock,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print('STATIC_PARSE_AND_FREEZE_OK',len(paths))
