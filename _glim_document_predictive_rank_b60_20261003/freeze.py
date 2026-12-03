import ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent;B=R/'_glim_joint_field_graph_b59_20261002'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
old=json.loads((B/'LOCK.json').read_text());assert all(sha(Path(e['path']))==e['sha256'] for e in old['files']);files={Path(e['path']) for e in old['files']};files.update(B/n for n in ('LOCK.json','RESULT.json','AUDIT.json'));files.add(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz');files.update(H/n for n in ('CONTRACT.md','core.py','run.py','audit.py','watch.py','freeze.py'))
for n in ('core.py','run.py','audit.py','watch.py','freeze.py'):ast.parse((H/n).read_text())
assert not (H/'LOCK.json').exists();(H/'LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=sha(p)) for p in sorted(files)]),indent=2));print(json.dumps(dict(status='FROZEN_SYNTAX_PASS',files=len(files))))
