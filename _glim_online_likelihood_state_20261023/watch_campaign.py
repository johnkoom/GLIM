"""One supervisor: shared cumulative bounds, terminal seals, no model retries."""
import sys,os,time,json,subprocess,hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'campaign_output'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,value):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text());lock=json.loads((HERE/'LOCK.json').read_text())
    assert sha(HERE/'CONTRACT.json')==lock['contract_sha256']
    assert all(sha(p)==h for p,h in c['sources'].items()) and all(sha(p)==h for p,h in c['inputs'].items())
    OUT.mkdir(exist_ok=False)
    begin=time.time();supervisor_start=time.process_time();peak=0;completed_cpu=0.;records=[];stop=None;spawn_recovery=0
    write(OUT/'START.json',{'time':begin,'pid':os.getpid(),'contract_sha256':lock['contract_sha256'],'prior_preparation_budget_charge_seconds':c['preparation_cpu_reserve_seconds']})
    stages=[['prepare'],*[['fit',str(i)] for i in range(len(c['positive_eta_grid']))],['select'],['evaluate'],['audit'],['report']]
    def limited(active_cpu=0.):
        wall=time.time()-c['budget_wall_origin_epoch']
        cpu=c['preparation_cpu_reserve_seconds']+completed_cpu+active_cpu+time.process_time()-supervisor_start
        size=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
        if wall>c['wall_cap_seconds']:return 'WALL_CAP'
        if cpu>c['cpu_cap_seconds']:return 'CPU_CAP'
        if peak>c['rss_cap_bytes']:return 'SAMPLED_COMBINED_RSS_CAP'
        if size>c['output_cap_bytes']:return 'OUTPUT_CAP'
        return None
    for index,args in enumerate(stages):
        stop=limited()
        if stop:break
        stage='_'.join(args);stage_start=time.time();last_cpu=0.
        with (OUT/f'{index:02d}_{stage}.stdout').open('x',encoding='utf-8') as stdout,(OUT/f'{index:02d}_{stage}.stderr').open('x',encoding='utf-8') as stderr:
            while True:
                try:
                    child=subprocess.Popen([sys.executable,str(HERE/'campaign.py'),*args],stdout=stdout,stderr=stderr,cwd=str(HERE))
                    break
                except OSError as error:
                    if spawn_recovery>=1:
                        stop='SPAWN_FAILURE';child=None
                        write(OUT/'SPAWN_FAILURE.json',{'stage':stage,'error':repr(error),'child_pid_created':False})
                        break
                    spawn_recovery+=1
                    write(OUT/'SPAWN_RECOVERY.json',{'stage':stage,'error':repr(error),'child_pid_created':False,'scientific_settings_changed':False})
            if child is None:break
            proc=psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    times=proc.cpu_times();last_cpu=times.user+times.system
                    peak=max(peak,proc.memory_info().rss+psutil.Process().memory_info().rss)
                except psutil.NoSuchProcess:pass
                stop=limited(last_cpu)
                live={'stage':stage,'pid':child.pid,'completed_stages':len(records),'wall_from_budget_origin':time.time()-c['budget_wall_origin_epoch'],
                      'recorded_child_cpu_lower':completed_cpu+last_cpu,'sampled_combined_peak_rss':peak}
                temp=OUT/'LIVE.tmp';temp.write_text(json.dumps(live),encoding='utf-8');os.replace(temp,OUT/'LIVE.json')
                if stop:child.kill();child.wait();break
                time.sleep(.2)
            child.wait()
        # Includes a completion CPU snapshot when the process printed one.
        try:
            tail=json.loads((OUT/f'{index:02d}_{stage}.stdout').read_text().splitlines()[-1]);last_cpu=max(last_cpu,float(tail['cpu']))
        except (ValueError,KeyError,IndexError):pass
        completed_cpu+=last_cpu
        stop=stop or limited()
        records.append({'stage':stage,'exit_code':child.returncode,'wall_seconds':time.time()-stage_start,'recorded_cpu_lower':last_cpu})
        if stop or child.returncode:
            stop=stop or 'CHILD_FAILURE';break
    sources={p:sha(p)==h for p,h in c['sources'].items()};inputs={p:sha(p)==h for p,h in c['inputs'].items()}
    contract_ok=sha(HERE/'CONTRACT.json')==lock['contract_sha256'];hash_ok=contract_ok and all(sources.values()) and all(inputs.values())
    write(OUT/'HASH_AFTER.json',{'contract_unchanged':contract_ok,'sources':sources,'inputs':inputs,'all_match':hash_ok})
    stop=stop or limited()
    terminal='COMPLETE' if len(records)==len(stages) and not stop and hash_ok else 'SOURCE_OR_INPUT_CHANGED' if not hash_ok else stop or 'INCOMPLETE'
    write(OUT/'WATCH.json',{'status':terminal,'stages':records,'completed_stages':sum(r['exit_code']==0 for r in records),
        'supervised_wall_seconds':time.time()-begin,'wall_from_budget_origin':time.time()-c['budget_wall_origin_epoch'],
        'recorded_child_cpu_lower':completed_cpu,'supervisor_cpu_seconds':time.process_time()-supervisor_start,
        'preparation_cpu_budget_charge_not_measurement':c['preparation_cpu_reserve_seconds'],'sampled_combined_peak_rss':peak,
        'spawn_recovery_count':spawn_recovery,'scientific_retry_count':0,'hashes_unchanged':hash_ok})
    result=json.loads((OUT/'RESULT.json').read_text()) if terminal=='COMPLETE' else None
    classification=result['verdict'] if result else 'INCONCLUSIVE_'+str(terminal)
    write(OUT/'CLOSURE.json',{'classification':classification,'terminal':True,'candidate_sealed':True,'automatic_rerun':False,
        'persistent_goal_complete':False,'redteam_postreview_pending':True,'scientific_result_adoptable_after_postreview':terminal=='COMPLETE'})
    write(OUT/'TOTAL_COST.json',{'recorded_child_cpu_lower':completed_cpu,'supervisor_cpu_seconds':time.process_time()-supervisor_start,
        'supervised_wall_seconds':time.time()-begin,'preparation_wall_included_in_cap':True,
        'preparation_cpu_measured':False,'preparation_cpu_budget_charge_seconds':c['preparation_cpu_reserve_seconds'],
        'prior_rehearsals_and_reused_priors':'separate historical costs; not included in supervised totals',
        'reasoning_authoring_redteam_and_some_tool_costs':'not fully metered; this is not total research cost',
        'shared_modes':'prior/cache shared; not independently timed model costs','rss_scope':'supervisor and active child sampled; not all workspace processes',
        'output_bytes':sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())})
    print(json.dumps({'status':terminal,'classification':classification,'completed_stages':len(records)}))


if __name__=='__main__':main()
