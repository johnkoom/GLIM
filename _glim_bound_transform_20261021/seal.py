import ast,json,hashlib,random
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output/START.json').exists()
for p in HERE.glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
check=json.loads((HERE/'CHECK.json').read_text(encoding='utf-8'))
assert check['status']=='PASS_SYNTHETIC_AUTOMATIC_TRANSFORMS_AND_WHOLE_CREDIT'
assert json.loads((HERE/'CHECK_IO.json').read_text(encoding='utf-8'))['status']=='PASS_DOCUMENT_SHARD_ROUNDTRIP_EMPTY_AND_PRIOR_API'
assert json.loads((HERE/'CHECK_PIPELINE.json').read_text(encoding='utf-8'))['status']=='PASS_SYNTHETIC_PRIOR_BINDING_LOSS_AND_BOUNDARY_PIPELINE'
docsfile=ROOT/'_glim_scale_campaign_prepared_20261014/output/documents.jsonl'
docs=[json.loads(s) for s in docsfile.read_text(encoding='utf-8').splitlines()]
ids=[d['pageid'] for d in docs if d['partition']=='TRAIN']
assert len(docs)==216 and len(ids)==len(set(ids))==128 and all(0<len(d['text'])<=4000 for d in docs)
seeds=[1103,2801];folds={}
for seed in seeds:
    order=ids.copy();random.Random(seed).shuffle(order);folds[str(seed)]=[order[i:i+32] for i in range(0,128,32)]
kinds=['NATIVE','SHUFFLE','FREE','NO_BIT','CACHE_FREE']
names=[f'{kind}_{seed}' for seed in seeds for kind in kinds]+['FROZEN']
evaluation_order=[(name,'GLIM') for name in names]
evaluation_order += [(f'NATIVE_{seed}',kind) for kind in ('PACKED','INTEGER') for seed in seeds]
codec=ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
prior=ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/MODEL.bin.gz'
others=[
ROOT/'_glim_sparse_belief_20261020/belief.py',ROOT/'_glim_sparse_belief_20261020/check_v2.py',
ROOT/'_glim_online_radix_20261018/model.py',ROOT/'_glim_online_radix_20261018/radix.py',
ROOT/'_glim_field_credit_campaign_20261014/case.py',ROOT/'_glim_field_credit_campaign_20261014/field_credit.py',
*[ROOT/f'_glim_field_compiled_natural_prepared_20261012/{n}' for n in ('excluded.py','natural_inputs.py','routes.py','parent_source.py')],
*[ROOT/f'_glim_scale_campaign_prepared_20261014/{n}' for n in ('core.py','fit.py')],
ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/FIT.json',
ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/SCORES.json']
inputs=[docsfile,codec,prior,*others]
c={'created_utc':datetime.now(timezone.utc).isoformat(),'documents':str(docsfile),'codec':str(codec),'final_prior':str(prior),
   'sources':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')},
   'inputs':{str(p):sha(p) for p in inputs},'seeds':seeds,'folds':folds,'kinds':kinds,'names':names,'evaluation_order':evaluation_order,
   'quality_gain_bpc':.02,'ridge':.00001,'fit_iterations':24,'fit_evaluations':60,'prior_fit_soft_seconds':90,
   'cpu_seconds':3600,'wall_seconds':3600,'fold_seconds':300,'fit_seconds':420,'prepare_seconds':180,'evaluation_seconds':120,'audit_seconds':900,
   'rss_bytes':768*1024**2,'output_bytes':2*1024**3,
   'scope':'known216doc development; two4fold curricula, final128 consolidation; no unseen confirmation',
   'preparation_checks':{n:sha(HERE/n) for n in ('CHECK.json','CHECK_IO.json','CHECK_PIPELINE.json','SYNTHETIC_SHARD.npz')}}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as f:json.dump(c,f,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'sources':c['sources'],'inputs':c['inputs']},f,indent=2)
print(json.dumps({'status':'SEALED','normal_processes':8+1+10+len(evaluation_order),'contract_sha256':sha(HERE/'CONTRACT.json')}))
