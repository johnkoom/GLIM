import json,hashlib,ast,sys
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output/START.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
assert json.loads((HERE/'CHECK_FINAL.json').read_text(encoding='utf-8'))['status']=='PASS_SYNTHETIC_IMPLEMENTATION'
seeds=(1103,2801);policies=('FULL','ADAPTIVE','UNIFORM','FROZEN');order=[]
for i,stage in enumerate((16,48)):
    for si,seed in enumerate(seeds):
        rotation=policies[(i+si)%4:]+policies[:(i+si)%4]
        order.extend((stage,'GLIM',policy,seed,0) for policy in rotation)
    order.append((stage,'GLIM','BASE',1103,0))
arms=[(kind,policy) for kind in ('GLIM','PACKED','INTEGER') for policy in policies]
for si,seed in enumerate(seeds):
    offset=si*5;rotated=arms[offset:]+arms[:offset]
    order.extend((128,kind,policy,seed,0) for kind,policy in rotated)
order.extend((128,'GLIM','ADAPTIVE',seed,1) for seed in seeds)
order.append((128,'GLIM','BASE',1103,0))
assert len(order)==len(set(order))==45
doc=ROOT/'_glim_scale_campaign_prepared_20261014/output/documents.jsonl'
codec=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
reference=ROOT/'_glim_equal_prediction_cost_20261013/engine.py'
strong={name:str(ROOT/f'_glim_field_credit_campaign_20261014/output/stage_128/{name}/SCORES.json') for name in ('NATIVE_FIELD','JAMO_SPARSE')}
inputs=[doc,codec,reference,ROOT/'_glim_online_radix_20261018/model.py',ROOT/'_glim_online_radix_20261018/radix.py',*[Path(p) for p in strong.values()]]
c={'created_utc':datetime.now(timezone.utc).isoformat(),'documents':str(doc),'codec':str(codec),'reference_engine':str(reference),
   'strong_quality_controls':strong,'inputs':{str(p):sha(p) for p in inputs},
   'sources':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')},
   'preparation_evidence':{p.name:sha(p) for p in HERE.glob('CHECK*.json')},
   'order':order,'wall_seconds':1800,'cpu_seconds':1800,'case_seconds':240,'rss_bytes':1024**3,'output_bytes':1024**3,
   'preregistered_quality_gain_bpc':.02,'efficiency_wall_ratio':.8,'efficiency_cpu_ratio':1.1,
   'noninferiority_bpc':.002,'base_minimum_gain_bpc':.01,'budget_controls_minimum_gain_bpc':.005,
   'scope':'known216doc development; no independent-confirmation or breakthrough claims','python':sys.version}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as f:json.dump(c,f,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'inputs':c['inputs'],'sources':c['sources']},f,indent=2)
print(json.dumps({'status':'SEALED','jobs':len(order),'contract_sha256':sha(HERE/'CONTRACT.json')}))
