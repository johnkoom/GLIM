import json,hashlib
from pathlib import Path
h=Path(__file__).resolve().parent;r=h.parent;b=r/'_glim_relative_rules_b86_20261004';p=r/'_glim_conditional_templates_b85_20261004'
assert not (h/'REPRO_LOCK.json').exists()
paths=[h/n for n in ('CONTRACT.md','reproduce.py','watch.py','setup_repro_lock.py')]+[b/'CLOSURE.json',b/'core.py',p/'MODEL.json',p/'FIT_SPLIT.json']
(h/'REPRO_LOCK.json').write_text(json.dumps(dict(files=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in paths]),ensure_ascii=False,indent=2),encoding='utf8')
print('REPRO LOCK WRITTEN')
