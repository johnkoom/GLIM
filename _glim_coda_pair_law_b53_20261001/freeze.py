import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((R/'_glim_shared_field_learning_b52_20261001/LOCK.json').read_text());assert all(sha(Path(x['path']))==x['sha256'] for x in old['files']);files={Path(x['path']) for x in old['files']}
files.update(R/'_glim_shared_field_learning_b52_20261001'/x for x in ('LOCK.json','RESULT.json','AUDIT.json'))
files.update(H/x for x in ('CONTRACT.md','core.py','run.py','audit.py','watch.py','freeze.py'))
for name in ('core.py','run.py','audit.py','watch.py','freeze.py'):ast.parse((H/name).read_text())
assert not (H/'LOCK.json').exists();lock=dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)],contract='B53 pre-execution freeze; previous B52 lock verified unchanged')
(H/'LOCK.json').write_text(json.dumps(lock,indent=2));print(json.dumps(dict(status='FROZEN_SYNTAX_PASS',files=len(files))))
