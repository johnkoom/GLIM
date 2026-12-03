import ast,json,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output/START.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
check=json.loads((HERE/'CHECK_FINAL.json').read_text(encoding='utf-8'))
assert check['status']=='PASS_ORIGINAL_DENSE_SYNTHETIC_REFERENCE' and len(check['checks'])==18
arms=[(controller,kind,mode) for controller in ('NATIVE','JAMO') for kind in ('GLIM','PACKED','INTEGER') for mode in ('DENSE','EXACT_ACTIVE','PRUNE')]
order=[]
for repeat,offset in ((0,0),(1,6),(2,12)):
    rotated=arms[offset:]+arms[:offset];order.extend((*row,repeat) for row in rotated)
assert len(order)==len(set(order))==54
sources={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')}
models={controller:str(ROOT/f'_glim_field_credit_campaign_20261014/output/stage_128/{name}/MODEL.bin.gz') for controller,name in (('NATIVE','NATIVE_FIELD'),('JAMO','JAMO_SPARSE'))}
scores={controller:str(ROOT/f'_glim_field_credit_campaign_20261014/output/stage_128/{name}/SCORES.json') for controller,name in (('NATIVE','NATIVE_FIELD'),('JAMO','JAMO_SPARSE'))}
codec=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
docs=ROOT/'_glim_scale_campaign_prepared_20261014/output/documents.jsonl'
others=[ROOT/'_glim_online_radix_20261018/model.py',ROOT/'_glim_online_radix_20261018/radix.py',
        ROOT/'_glim_field_credit_campaign_20261014/case.py',ROOT/'_glim_field_credit_campaign_20261014/field_credit.py',
        *[ROOT/f'_glim_field_compiled_natural_prepared_20261012/{name}' for name in ('excluded.py','natural_inputs.py','routes.py','parent_source.py')],
        *[ROOT/f'_glim_scale_campaign_prepared_20261014/{name}' for name in ('core.py','fit.py')]]
inputs=[codec,docs,*map(Path,models.values()),*map(Path,scores.values()),*others]
c={'created_utc':datetime.now(timezone.utc).isoformat(),'python':sys.version,'scope':'known216doc frozen inference development, no training or independent confirmation',
   'frozen_models':models,'frozen_scores':scores,'codec':str(codec),'documents':str(docs),
   'inputs':{str(p):sha(p) for p in inputs},'sources':sources,'epsilon':.001,'order':order,
   'wall_seconds':3600,'cpu_seconds':3600,'case_seconds':240,'audit_seconds':600,'rss_bytes':1024**3,'output_bytes':1024**3,
   'quality_delta_upper95_bpc':.002,'wall_ratio_max':.8,'cpu_ratio_max':1.1,
   'primary':'JAMO_GLIM_PRUNE versus fastest same-controller exact codec/mode',
   'native_physical_comparator':'same-controller fastest compact PRUNE, separate gate',
   'preparation':{p.name:sha(p) for p in HERE.glob('CHECK*.json')}}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as f:json.dump(c,f,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'sources':sources,'inputs':c['inputs']},f,indent=2)
print(json.dumps({'status':'SEALED','cases':len(order),'contract_sha256':sha(HERE/'CONTRACT.json')}))
