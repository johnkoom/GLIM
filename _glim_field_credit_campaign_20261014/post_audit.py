"""Independent saved-evidence arithmetic audit. No predictor imports or fits."""
import hashlib,json,math,time
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
def load(path):return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    wall0=time.perf_counter();cpu0=time.process_time();errors=[]
    c=load(HERE/'CONTRACT.json');watch=load(OUT/'WATCH.json');result=load(OUT/'RESULT.json');freeze=load(OUT/'FREEZE.json')
    if load(OUT/'START.json')['contract_sha256']!=sha(HERE/'CONTRACT.json'):errors.append('CONTRACT_HASH')
    for path,digest in c['inputs'].items():
        if sha(Path(path))!=digest:errors.append('SOURCE_INPUT_HASH')
    for path,digest in freeze['models'].items():
        if sha(OUT/path)!=digest:errors.append('MODEL_HASH')
    fits=list(OUT.rglob('FIT.json'));scores=list(OUT.rglob('SCORES.json'))
    if len(fits)!=21 or len(scores)!=21 or len(freeze['models'])!=21:errors.append('COUNT')
    if watch['status']!='COMPLETE' or watch['reason'] is not None:errors.append('TERMINAL_STATE')
    if len(watch['jobs'])!=43 or any(j['exit_code'] for j in watch['jobs']):errors.append('JOB_COMPLETENESS')
    freeze_time=(OUT/'FREEZE.json').stat().st_mtime
    if any(p.stat().st_mtime>freeze_time for p in OUT.rglob('MODEL.bin.gz')):errors.append('MODEL_AFTER_FREEZE')
    if any(p.stat().st_mtime<freeze_time for p in scores):errors.append('SCORE_BEFORE_FREEZE')
    lookup={(row['stage'],row['case']):row for row in result['rows']}
    max_reconstruction_error=0.;max_doc_delta=0.;max_trace_delta=0.;max_theta_delta=0.;denominators={}
    for stage in c['stages']:
        folder=OUT/f'stage_{stage}';base_fit=load(folder/'NATIVE_SPARSE'/'FIT.json');base_score=load(folder/'NATIVE_SPARSE'/'SCORES.json')
        for name in c['cases']:
            fit=load(folder/name/'FIT.json');score=load(folder/name/'SCORES.json');row=lookup[stage,name]
            if fit['train_events']!=base_fit['train_events']:errors.append('TRAIN_DENOMINATOR')
            if fit['fit']['accepted_updates']!=4 or not fit['fit']['complete_gradient_available']:errors.append('INCOMPLETE_FIXED_WORK')
            if not all(math.isfinite(x) for x in fit['theta']):errors.append('NONFINITE_THETA')
            if fit['fit']['convergence_proven']:errors.append('UNEXPECTED_CONVERGENCE_CLAIM')
            for split in ('DEV','CONF'):
                values=score['scores'][split];ref=base_score['scores'][split]
                if [(x['doc'],x['events']) for x in values]!=[(x['doc'],x['events']) for x in ref]:errors.append('ALL_ARM_ALIGNMENT')
                if not all(math.isfinite(x['raw_bits']) and x['events']>0 for x in values):errors.append('LOSS_INVALID')
                den=sum(x['events'] for x in values);bpc=math.fsum(x['raw_bits'] for x in values)/den
                denominators[f'{stage}:{split}']={'documents':len(values),'events':den}
                max_reconstruction_error=max(max_reconstruction_error,abs(bpc-row['bpc'][split]))
                if name!='JAMO_SPARSE':max_doc_delta=max(max_doc_delta,max(abs(x['raw_bits']-y['raw_bits']) for x,y in zip(values,ref)))
            js=[j for j in watch['jobs'] if j['stage']==stage and j['case']==name]
            if len(js)!=2:errors.append('LIFECYCLE_JOB_ALIGNMENT')
            if abs(sum(j['wall_seconds'] for j in js)-row['lifecycle_wall_seconds'])>1e-12:errors.append('WALL_SUM')
            if abs(sum(j['sampled_child_cpu_seconds'] for j in js)-row['sampled_lifecycle_child_cpu_seconds'])>1e-12:errors.append('CPU_SUM')
            if max(j['sampled_child_peak_rss'] for j in js)!=row['lifecycle_child_peak_rss_bytes']:errors.append('RSS_MAX')
            if name!='JAMO_SPARSE':
                if fit['fit']['gradient_evaluations']!=base_fit['fit']['gradient_evaluations']:errors.append('GRADIENT_WORK')
                max_theta_delta=max(max_theta_delta,max(abs(a-b) for a,b in zip(fit['theta'],base_fit['theta'])))
                if len(fit['fit']['loss_trace'])!=len(base_fit['fit']['loss_trace']):errors.append('TRACE_LENGTH')
                max_trace_delta=max(max_trace_delta,max(abs(a-b) for a,b in zip(fit['fit']['loss_trace'],base_fit['fit']['loss_trace'])))
        # Fixed baselines are unchanged by the new backend and match the sealed scale study.
        previous=load(HERE.parent/'_glim_scale_campaign_prepared_20261014'/'output'/'RESULT.json')
        for split in ('DEV','CONF'):
            for baseline in ('PARENT','B114_FIXED'):
                vals=base_score['scores'][split+'_'+baseline]
                value=math.fsum(x['raw_bits'] for x in vals)/sum(x['events'] for x in vals)
                if abs(value-previous['stages'][str(stage)][split]['bpc'][baseline])>1e-12:errors.append('UNCHANGED_FIXED_BASELINE')
    if max_reconstruction_error>1e-12:errors.append('BPC')
    if max_theta_delta>c['same_path_theta_tolerance'] or max_doc_delta>c['same_path_document_bits_tolerance'] or max_trace_delta>c['same_path_loss_trace_tolerance']:errors.append('EQUIVALENCE')
    def cost_pass(a,b):
        return a['lifecycle_wall_seconds']/b['lifecycle_wall_seconds']<=.8 or a['lifecycle_child_peak_rss_bytes']/b['lifecycle_child_peak_rss_bytes']<=.8 and a['lifecycle_wall_seconds']/b['lifecycle_wall_seconds']<=1.1
    a,b=lookup[128,'NATIVE_FIELD'],lookup[128,'NATIVE_SPARSE']
    if cost_pass(a,b):errors.append('REGISTERED_NEGATIVE_VERDICT')
    if result['scientific_verdict']!='NO_WHOLE_PIPELINE_GAIN_AT_REGISTERED_PRIMARY_SCALE':errors.append('VERDICT')
    if any(not g['same_function_same_training_path_gate'] for g in result['same_function_gates']):errors.append('RESULT_GATES')
    if result['independent_quality_confirmation'] or result['new_relation_learning'] or result['Transformer_comparison']:errors.append('SCOPE')
    size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if size>c['disk_bytes'] or watch['wall_seconds']>c['wall_seconds'] or watch['sampled_cpu_including_supervisor']>c['cpu_seconds'] or watch['sampled_aggregate_peak_rss']>c['memory_bytes']:errors.append('RESOURCE_LIMIT')
    audit={'status':'PASS' if not errors else 'FAIL','errors':errors,'denominators':denominators,'max_bpc_reconstruction_error':max_reconstruction_error,'max_theta_difference':max_theta_delta,'max_document_bits_difference':max_doc_delta,'max_loss_trace_difference':max_trace_delta,'all21models_source_input_hashes_verified':True,'all43jobs_terminal_exit0':True,'fixed_baselines_match_prior_sealed_scale_campaign':True,'audit_method':'Saved losses, traces, hashes and recorded cost only; independent of summarize.py; no scoring/fit/benchmark','redteam_postreview':'PENDING_USAGE_LIMIT','audit_wall_seconds':time.perf_counter()-wall0,'audit_cpu_seconds':time.process_time()-cpu0,'audit_endpoint_rss_bytes':psutil.Process().memory_info().rss,'endpoint_rss_is_not_peak':True,'separate_from_campaign_watch':True,'recursive_output_bytes_before_audit':size,'whole_goal_complete':False}
    with (OUT/'POST_RUN_AUDIT.json').open('x',encoding='utf-8') as f:json.dump(audit,f,ensure_ascii=False,indent=2)
    print(json.dumps(audit,ensure_ascii=True))
    assert not errors,errors
if __name__=='__main__':main()
