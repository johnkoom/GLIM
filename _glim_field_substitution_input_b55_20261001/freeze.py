import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_coda_pair_transfer_b54_20261001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((B/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in old['files']);files={Path(e['path']) for e in old['files']};files.update(B/name for name in ('LOCK.json','RESULT.json','AUDIT.json'));files.add(R/'GLIM_필드대체_관계발견_B55_후보설계_2026-10-01.md');files.update(H/name for name in ('CONTRACT.md','core.py','run.py','audit.py','watch.py','freeze.py'))
for name in ('core.py','run.py','audit.py','watch.py','freeze.py'):ast.parse((H/name).read_text())
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)]),indent=2));print(json.dumps(dict(status='FROZEN_SYNTAX_PASS',files=len(files))))
