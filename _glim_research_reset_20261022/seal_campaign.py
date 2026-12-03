"""Freeze a new campaign, preserving all earlier campaigns and records."""
import json,hashlib,time
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
old=json.loads((ROOT/'_glim_distribution_memory_20261021/CONTRACT.json').read_text(encoding='utf-8'))
priors=[old['meta_priors'][f'1103_{i}'] for i in range(4)]
manifests=[str(ROOT/f'_glim_bound_transform_20261021/output/FOLD_1103_{i}/RESULT.json') for i in range(4)]
inputs=[old['codec'],old['documents'],old['final_prior'],*priors,*manifests]
assert not (HERE/'CONTRACT.json').exists()
sources={}
for folder in (HERE,ROOT/'_glim_sparse_belief_20261020',ROOT/'_glim_online_radix_20261018',ROOT/'_glim_field_credit_campaign_20261014',ROOT/'_glim_scale_campaign_prepared_20261014',ROOT/'_glim_field_compiled_natural_prepared_20261012'):
    for file in folder.glob('*.py'):
        relative=str(file.relative_to(ROOT));sources[str(Path('..')/relative)]=sha(file)
sources['CONTRACT.md']=sha(HERE/'CONTRACT.md')
sources['PREEXEC_REVIEW.md']=sha(HERE/'PREEXEC_REVIEW.md')
value={'created_utc_seconds':time.time(),'codec':old['codec'],'documents':old['documents'],
       'final_prior':old['final_prior'],'meta_priors':priors,'fold_manifests':manifests,
       'folds':old['folds']['1103'],'sources':sources,'inputs':{p:sha(Path(p)) for p in inputs},
       'cpu_cap':14400,'wall_cap':14400,'rss_cap':1024**3,'output_cap':512*1024**2,
       'primary_gate_bpc':.02,'bootstrap_draws':5000,'bootstrap_seed':2026102201,
       'bootstrap_quantile':.05/8,'unseen_confirmation_ready':False,'automatic_restarts':0}
with (HERE/'CONTRACT.json').open('x',encoding='utf-8') as file:json.dump(value,file,indent=2)
with (HERE/'LOCK.json').open('x',encoding='utf-8') as file:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'sources':sources},file,indent=2)
print(json.dumps({'sources':len(sources),'inputs':len(inputs),'contract_sha256':sha(HERE/'CONTRACT.json')}))
