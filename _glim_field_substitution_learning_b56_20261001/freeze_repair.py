import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((H/'LOCK_01_before_audit_repair.json').read_text());files=set()
for e in old['files']:
    p=Path(e['path']);check=H/'audit_01_failed.py' if p==H/'audit.py' else p;assert sha(check)==e['sha256'];files.add(p)
files.update(H/n for n in ('audit_01_failed.py','LOCK_01_before_audit_repair.json','diagnose_audit.py','AUDIT_ROOT_CAUSE.json','REPAIR.md','freeze_repair.py','RESULT.json'))
ast.parse((H/'audit.py').read_text());assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)],repair='Reference second posterior direct, original main/result/tolerances unchanged'),indent=2));print(json.dumps(dict(status='REPAIR_FROZEN',files=len(files))))
