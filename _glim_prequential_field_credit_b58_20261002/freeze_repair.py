import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((H/'LOCK_01_before_audit_repair.json').read_text());audit=H/'audit.py';failed=H/'audit_01_failed.py'
for e in old['files']:
    p=Path(e['path']);assert sha(failed if p==audit else p)==e['sha256']
assert 'o.RADIX' not in audit.read_text();ast.parse(audit.read_text());files={Path(e['path']) for e in old['files']};files.update(H/n for n in ('audit_01_failed.py','LOCK_01_before_audit_repair.json','REPAIR.md','freeze_repair.py','RESULT.json','PROBABILITIES.npz','WATCH_01_run.json','WATCH_02_audit.json'));(H/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)]),indent=2));print(json.dumps(dict(status='REPAIR_FROZEN_SYNTAX_PASS',files=len(files),result_sha256=sha(H/'RESULT.json'))))
