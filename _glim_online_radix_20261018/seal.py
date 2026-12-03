"""Seal the once-only natural campaign before any measured model fit."""
import ast,hashlib,json,platform,sys
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output'/'START.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
doc=ROOT/'_glim_scale_campaign_prepared_20261014/output/documents.jsonl'
codec=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
ref=ROOT/'_glim_equal_prediction_cost_20261013/engine.py'
arms=[(kind,backend) for kind in ('GLIM','PACKED','INTEGER') for backend in ('DICT','CSR','RADIX')]
order=[]
for i,stage in enumerate((16,48,128)):
    rotated=arms[i*3:]+arms[:i*3]
    order.extend((stage,k,b,0) for k,b in rotated)
for repeat,offset in ((1,0),(2,3)):
    rotated=arms[offset:]+arms[:offset]
    order.extend((128,k,b,repeat) for k,b in rotated)
assert len(order)==45 and len(set(order))==45
c={'created_utc':datetime.now(timezone.utc).isoformat(),'documents':str(doc),'codec':str(codec),'reference_engine':str(ref),
   'inputs':{str(p):sha(p) for p in (doc,codec,ref)},
   'sources':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')},
   'preparation_evidence':{p.name:sha(p) for p in HERE.glob('*CHECK*.json')},
   'order':order,'cpu_seconds':3600,'wall_seconds':3600,'case_seconds':240,
   'rss_bytes':1024**3,'output_bytes':1024**3,'platform':platform.platform(),'python':sys.version,
   'gate':{'primary_stage':128,'technical_repeats':3,'wall_ratio_max':.8,'cpu_ratio_max':1.1,
           'probability_max_error':1e-12,'bpc_max_error':1e-10},
   'scope':'exposed development, exact probability cost; no new relation learning or independent quality'}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as f:json.dump(c,f,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'sources':c['sources'],'inputs':c['inputs']},f,indent=2)
print(json.dumps({'status':'SEALED','jobs':len(order),'contract_sha256':sha(HERE/'CONTRACT.json')}))
