"""Generate the fixed contract only after the recorded independent pre-review."""
import json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.special import expit
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_research_reset_20261022'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,indent=2,allow_nan=False)
def main():
    assert not (HERE/'CONTRACT.json').exists() and not (HERE/'campaign_output').exists()
    assert (HERE/'PREEXEC_REVIEW.md').exists()
    check=json.loads((HERE/'PREFLIGHT_CAMPAIGN.json').read_text());assert check['status']=='INTEGRATED_CAMPAIGN_BOUNDARIES_PASS'
    old=json.loads((OLD/'CONTRACT.json').read_text());lock=json.loads((OLD/'LOCK.json').read_text())
    assert sha(OLD/'CONTRACT.json')==lock['contract_sha256']
    assert all(sha(OLD/p)==h for p,h in old['sources'].items()) and all(sha(p)==h for p,h in old['inputs'].items())
    assert json.loads((OLD/'campaign_output/AUDIT.json').read_text())['status']=='PASS'
    assert json.loads((OLD/'campaign_output/WATCH.json').read_text())['status']=='COMPLETE'
    c={k:old[k] for k in ('codec','documents','folds','meta_priors','fold_manifests','final_prior')}
    c.update({'old_eval':str(OLD/'campaign_output/EVAL.pkl.gz'),
        'old_cache_predictions':str(OLD/'campaign_output/CACHE.PRED.pkl.gz'),
        'old_nobit_predictions':str(OLD/'campaign_output/NO_BIT_FBF.PRED.pkl.gz'),
        'positive_eta_grid':[.01,.1,1.],'eta_tie_bpc':1e-12,
        'cache_lambda':float(expit(np.load(OLD/'campaign_output/CACHE.npz')['parameters'][-1])),
        'bootstrap_draws':5000,'bootstrap_seed':2026102301,'minimum_gain_bpc':.02,'primary_comparisons':9,
        'cpu_cap_seconds':14400,'wall_cap_seconds':14400,'rss_cap_bytes':1024**3,'output_cap_bytes':512*1024**2,
        'preparation_cpu_reserve_seconds':900,'budget_wall_origin_epoch':(ROOT/'GLIM_EXECUTION_GOAL_2026-10-23.md').stat().st_mtime,
        'created_epoch':time.time(),'unseen_confirmation_ready':False,'scientific_stage_retries':0,'pre_pid_spawn_recovery_max':1})
    assert c['wall_cap_seconds']-(time.time()-c['budget_wall_origin_epoch'])>=11768,'not enough remaining wall budget for registered full pipeline estimate'
    sources={str((OLD/p).resolve()):h for p,h in old['sources'].items()}
    snapshot_source=ROOT/'_glim_distribution_memory_20261021/snapshots.py'
    sources[str(snapshot_source.resolve())]=sha(snapshot_source)
    for p in HERE.glob('*.py'):sources[str(p.resolve())]=sha(p)
    for name in ('CONTRACT.md','PREEXEC_REVIEW.md','REHEARSAL_REVIEW.md','PREFLIGHT_CAMPAIGN.json','LOG_BOUNDARY_CHECK.json','PREPARATION_ERRORS.json'):
        p=HERE/name;sources[str(p.resolve())]=sha(p)
    inputs=dict(old['inputs'])
    for p in [OLD/'CONTRACT.json',OLD/'LOCK.json',OLD/'campaign_output/CACHE.npz',OLD/'campaign_output/EVAL.pkl.gz',
              OLD/'campaign_output/CACHE.PRED.pkl.gz',OLD/'campaign_output/NO_BIT_FBF.PRED.pkl.gz',
              OLD/'campaign_output/AUDIT.json',OLD/'campaign_output/WATCH.json',ROOT/'GLIM_EXECUTION_GOAL_2026-10-23.md']:
        inputs[str(p.resolve())]=sha(p)
    c['sources']=sources;c['inputs']=inputs
    write(HERE/'CONTRACT.json',c);write(HERE/'LOCK.json',{'contract_sha256':sha(HERE/'CONTRACT.json'),'source_count':len(sources),'input_count':len(inputs),'time':time.time()})
    print(json.dumps({'sealed':True,'contract_sha256':sha(HERE/'CONTRACT.json'),'source_count':len(sources),'input_count':len(inputs),'wall_seconds_already_charged':time.time()-c['budget_wall_origin_epoch']}))


if __name__=='__main__':main()
