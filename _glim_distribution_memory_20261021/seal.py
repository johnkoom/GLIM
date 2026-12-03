import time,json,hashlib,ast,sys
from pathlib import Path
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def main():
    start=time.perf_counter();assert not (HERE/'CONTRACT.json').exists() and not (HERE/'output/START.json').exists()
    for path in HERE.glob('*.py'):ast.parse(path.read_text(encoding='utf-8-sig'))
    checks=('CHECK_SNAPSHOTS.json','CHECK_LEARNING.json','CHECK_ARCHIVE.json','CHECK_CODECS.json','CHECK_AUDIT.json')
    for name in checks:assert json.loads((HERE/name).read_text(encoding='utf-8-sig'))['status'].startswith('PASS_')
    old_folder=ROOT/'_glim_bound_transform_20261021';old=json.loads((old_folder/'CONTRACT.json').read_text(encoding='utf-8-sig'))
    closure=json.loads((old_folder/'output/CLOSURE.json').read_text(encoding='utf-8-sig'));assert closure['status']=='CLOSED_OUTPUT_CAP_BEFORE_CALL_LEARNER'
    docs=[json.loads(line) for line in Path(old['documents']).read_text(encoding='utf-8-sig').splitlines()];training={d['pageid'] for d in docs if d['partition']=='TRAIN'}
    assert len(docs)==216 and len(training)==128
    meta_priors={};extra=[old_folder/'CONTRACT.json',old_folder/'output/CLOSURE.json',old_folder/'output/WATCH.json',old_folder/'pipeline.py',old_folder/'programs.py']
    for seed in old['seeds']:
        folds=old['folds'][str(seed)];assert len(folds)==4 and set(sum(folds,[]))==training and len(sum(folds,[]))==128
        for index,held in enumerate(folds):
            assert len(held)==32;folder=old_folder/f'output/FOLD_{seed}_{index}';result_path=folder/'RESULT.json';result=json.loads(result_path.read_text(encoding='utf-8-sig'))
            background=[i for row in folds for i in row if i not in held]
            assert result['held_ids']==held and result['background_ids']==background
            prior=folder/'PRIOR.pkl.gz';assert sha(prior)==result['prior_sha256'];meta_priors[f'{seed}_{index}']=str(prior);extra.extend((prior,result_path))
    inputs={str(p):sha(p) for p in extra}
    for name,digest in old['inputs'].items():assert sha(name)==digest;inputs[name]=digest
    prep=[json.loads(p.read_text(encoding='utf-8-sig')) for p in HERE.glob('*_WATCH.json')]
    assert all(r['status']=='COMPLETE' for r in prep)
    kinds=('NATIVE','SHUFFLE','FREE','NO_BIT','CURRENT','IDENTITY','POINT');names=[f'{kind}_{seed}' for kind in kinds for seed in old['seeds']]
    evaluation_order=[('FROZEN','GLIM'),*[(name,'GLIM') for name in names],*[(f'NATIVE_{seed}',codec) for seed in old['seeds'] for codec in ('PACKED','INTEGER')]]
    elapsed=time.perf_counter()-start;cpu=time.process_time()
    c={'created_utc':datetime.now(timezone.utc).isoformat(),'documents':old['documents'],'codec':old['codec'],'final_prior':old['final_prior'],'folds':old['folds'],'seeds':old['seeds'],'meta_priors':meta_priors,'names':names,'evaluation_order':evaluation_order,'quality_gain_bpc':.02,'ridge':.00001,'fit_iterations':32,'fit_evaluations':80,'cpu_seconds':3600,'wall_seconds':3600,'rss_bytes':768*1024**2,'output_bytes':1024**3,'meta_seconds':180,'final_seconds':600,'fit_seconds':420,'evaluation_seconds':90,'audit_seconds':900,'full_scalar_audit_snapshots':24,'preparation_wall_seconds':sum(r['wall_seconds'] for r in prep)+elapsed,'preparation_cpu_lower_bound':sum(r['child_cpu_lower_bound']+r['supervisor_cpu'] for r in prep)+cpu,'seal_recorded_wall_lower_bound':elapsed,'seal_recorded_cpu_lower_bound':cpu,'reused_background_cost_scope':'previous8 background fit jobs, full cost including non-reused trace/catalogue work; final prior FIT timing separately; do not add twice to new supervised budget','scope':'exposed216doc development; whole raw loss; boundary-only distribution transport; no independent confirmation','inputs':inputs,'preparation_checks':{n:sha(HERE/n) for n in checks},'sources':{p.name:sha(p) for p in HERE.iterdir() if p.suffix in ('.py','.md')}}
    for name,data in (('CONTRACT.json',c),('LOCK.json',{'contract_sha256':None,'sources':c['sources'],'inputs':inputs})):
        if name=='LOCK.json':data['contract_sha256']=sha(HERE/'CONTRACT.json')
        with (HERE/name).open('x',encoding='utf-8') as f:json.dump(data,f,indent=2)
    print(json.dumps({'status':'SEALED','normal_processes':42,'contract_sha256':sha(HERE/'CONTRACT.json')}))
if __name__=='__main__':main()
