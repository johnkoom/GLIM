import ast,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output/START.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
check=json.loads((HERE/'CHECK_FINAL.json').read_text(encoding='utf-8'));assert len(check['checks'])==12
docsfile=ROOT/'_glim_scale_campaign_prepared_20261014/output/documents.jsonl'
docs=[json.loads(s) for s in docsfile.read_text(encoding='utf-8').splitlines()];train=[d for d in docs if d['partition']=='TRAIN']
assert len(train)==128 and len(docs)==216
assert all(0<len(d['text'])<=4000 for d in docs)
seeds=[1103,2801];fits=[(kind,seed) for seed in seeds for kind in ('NATIVE','SHUFFLE','FREE','DIAGONAL')]
names=[f'{kind}_{seed}' for kind,seed in fits]+['IDENTITY','UNIFORM','BASE','FROZEN']
order=[]
for i,kind in enumerate(('GLIM','PACKED','INTEGER')):
    rotated=names[4*i:]+names[:4*i];order.extend((name,kind) for name in rotated)
codec=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
models={str(stage):str(ROOT/f'_glim_field_credit_campaign_20261014/output/stage_{stage}/JAMO_SPARSE/MODEL.bin.gz') for stage in (48,128)}
external=[ROOT/'_glim_sparse_belief_20261020/belief.py',ROOT/'_glim_sparse_belief_20261020/check_v2.py',
          ROOT/'_glim_online_radix_20261018/model.py',ROOT/'_glim_online_radix_20261018/radix.py',
          ROOT/'_glim_field_credit_campaign_20261014/case.py',ROOT/'_glim_field_credit_campaign_20261014/field_credit.py',
          *[ROOT/f'_glim_field_compiled_natural_prepared_20261012/{n}' for n in ('excluded.py','natural_inputs.py','routes.py','parent_source.py')],
          *[ROOT/f'_glim_scale_campaign_prepared_20261014/{n}' for n in ('core.py','fit.py')],
          *[ROOT/f'_glim_field_credit_campaign_20261014/output/stage_{stage}/JAMO_SPARSE/FIT.json' for stage in (48,128)]]
sources={p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')}
inputs=[docsfile,codec,*map(Path,models.values()),*external]
for p in inputs:assert p.exists()
c={'created_utc':datetime.now(timezone.utc).isoformat(),'sources':sources,'inputs':{str(p):sha(p) for p in inputs},'documents':str(docsfile),'codec':str(codec),'models':models,
   'background_ids':[d['pageid'] for d in train[:48]],'episode_ids':[d['pageid'] for d in train[48:]],'seeds':seeds,'fit_order':fits,'names':names,'evaluation_order':order,
   'ridge':.0001,'fit_iterations':24,'fit_evaluations':60,'quality_gain_bpc':.02,
   'wall_seconds':1800,'cpu_seconds':1800,'case_seconds':180,'audit_seconds':600,'rss_bytes':1024**3,'output_bytes':1024**3,
   'scope':'known216doc exposed development; background48 excludes meta80; fixed final128 consolidation; no unseen confirmation',
   'check_sha256':sha(HERE/'CHECK_FINAL.json')}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as f:json.dump(c,f,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'sources':sources,'inputs':c['inputs']},f,indent=2)
print(json.dumps({'status':'SEALED','processes':1+len(fits)+len(order),'contract_sha256':sha(HERE/'CONTRACT.json')}))
