import time,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parent;HERE=ROOT/'_glim_distribution_memory_20261021';OUT=HERE/'output'
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def write(name,value):
    with (OUT/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def main():
    start=time.perf_counter();cpu=time.process_time();c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'));w=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));a=json.loads((OUT/'AUDIT_WATCH.json').read_text(encoding='utf-8'))
    assert w['status']=='COMPLETE' and len(w['jobs'])==42 and a['status']=='STOPPED'
    assert all(sha(HERE/n)==h for n,h in c['sources'].items()) and all(sha(p)==h for p,h in c['inputs'].items())
    assert all(sha(HERE/n)==h for n,h in c['preparation_checks'].items())
    results={};fits={}
    for name in ['FROZEN',*c['names']]:
        r=json.loads((OUT/f'EVAL_{name}_GLIM/RESULT.json').read_text(encoding='utf-8'));results[name]={'bpc':r['bpc'],'events':r['events'],'rows':r['rows']}
        if name!='FROZEN':fits[name]=json.loads((OUT/f'FIT_{name}/RESULT.json').read_text(encoding='utf-8'))
    write('UNVALIDATED_RAW_SUMMARY.json',{'status':'UNVALIDATED_RAW_SCORES_ONLY','results':results,'all_fits_iterations32':all(f['iterations']==32 for f in fits.values()),'gate_not_computed_by_completed_audit':True})
    old=json.loads((ROOT/'_glim_bound_transform_20261021/output/WATCH.json').read_text(encoding='utf-8'));reused=[j for j in old['jobs'] if j['label'].startswith('FOLD_')]
    cost={'new_run_supervised_wall_seconds':w['wall_seconds'],'failed_audit_supervised_wall_seconds':a['wall_seconds'],'new_run_and_audit_supervised_wall_seconds':w['wall_seconds']+a['wall_seconds'],'new_run_child_cpu_lower_bound':w['child_cpu_lower_bound'],'new_run_supervisor_cpu':w['supervisor_cpu'],'failed_audit_child_cpu_lower_bound':a['child_cpu_lower_bound'],'failed_audit_supervisor_cpu':a['supervisor_cpu'],'new_run_and_audit_cpu_lower_bound':w['child_cpu_lower_bound']+w['supervisor_cpu']+a['child_cpu_lower_bound']+a['supervisor_cpu'],'preparation_and_seal_wall_recorded_lower_bound':c['preparation_wall_seconds'],'preparation_and_seal_cpu_recorded_lower_bound':c['preparation_cpu_lower_bound'],'peak_sampled_aggregate_rss':max(w['peak_sampled_aggregate_rss'],a['peak_sampled_aggregate_rss']),'postmortem_tool_wall_seconds':.8644479,'postmortem_internal_cpu_seconds_excluding_imports':.03125,'postmortem_natural_model_replays':0,'reused8_background_jobs_historical_wall_seconds':sum(j['wall_seconds'] for j in reused),'reused8_background_jobs_historical_cpu_lower_bound':sum(j['child_cpu_seconds_lower_bound'] for j in reused),'reused8_background_cost_includes_extra_old_catalogue_and_trace_work':True,'final_prior_historical_cost_source':str(ROOT/'_glim_field_credit_campaign_20261014/output/stage_128/JAMO_SPARSE/FIT.json'),'not_an_exact_all_research_total':True,'unmeasured':['source writing and editing','Lumi and redteam reasoning','some source verification/import/startup intervals','calendar gaps between tools','amortized final prior full historical preparation and supervision'],'administrative_close_wall_seconds_lower_bound':time.perf_counter()-start,'administrative_close_cpu_seconds_lower_bound':time.process_time()-cpu}
    write('TOTAL_COST.json',cost)
    write('POSTRUN_HASH_CHECK.json',{'sources_unchanged':True,'inputs_unchanged':True,'preparation_checks_unchanged':True,'audit_source_sha256':sha(HERE/'audit.py'),'natural_retries':0,'audit_retries':0,'main_processes_complete':42,'audit_complete':False})
    print(json.dumps({'status':'AUDIT_INCOMPLETE_RECORDED','supervised_wall_seconds':cost['new_run_and_audit_supervised_wall_seconds'],'recorded_cpu_lower_bound':cost['new_run_and_audit_cpu_lower_bound'],'bpc_status':'UNVALIDATED'}))
if __name__=='__main__':main()
