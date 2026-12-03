import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_one_predicate_domains_b64_20261003';B65=R/'_glim_two_group_expressivity_b65_20261003'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((B/'LOCK.json').read_text());assert all(sha(Path(x['path']))==x['sha256'] for x in old['files']);files={Path(x['path']) for x in old['files']};files.update(B/n for n in ('LOCK.json','RESULT.json','AUDIT.json','MODELS.json','FEATURES.npz','FEATURE_DESCRIPTOR.json'));files.update(B65/n for n in ('RESULT.json','AUDIT.json','CONTRACT.md'));files.update(H/n for n in ('CONTRACT.md','core.py','run.py','audit.py','watch.py','freeze.py'))
for name in ('core.py','run.py','audit.py','watch.py','freeze.py'):ast.parse((H/name).read_text())
assert not(H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)]),indent=2));print(json.dumps(dict(status='FROZEN_SYNTAX_PASS',files=len(files))))
