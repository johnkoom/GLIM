"""Bounded supervisor. One invocation; no retries. Child stdout is always preserved."""
import json,sys,time,subprocess,hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent

def run(arguments,label,wall_cap,cpu_cap,rss_cap,output):
    started=time.perf_counter();supervisor_started=time.process_time();cpu=0.;peak=0;reason=None
    with (output/(label+'.stdout')).open('x',encoding='utf-8') as stdout,(output/(label+'.stderr')).open('x',encoding='utf-8') as stderr:
        p=subprocess.Popen([sys.executable,*arguments],cwd=HERE,stdout=stdout,stderr=stderr)
        process=psutil.Process(p.pid)
        while p.poll() is None:
            try:
                times=process.cpu_times();cpu=max(cpu,times.user+times.system)
                rss=process.memory_info().rss+psutil.Process().memory_info().rss;peak=max(peak,rss)
                if sum(x.stat().st_size for x in output.rglob('*') if x.is_file())>1024**3:reason='OUTPUT_CAP'
                elif time.perf_counter()-started>wall_cap:reason='WALL_CAP'
                elif cpu+time.process_time()-supervisor_started>cpu_cap:reason='CPU_CAP'
                elif rss>rss_cap:reason='RSS_CAP'
                if reason:p.kill();break
            except psutil.NoSuchProcess:break
            time.sleep(.04)
        code=p.wait()
    result={'command':arguments,'exit_code':code,'reason':reason,'started_perf_counter':started,'wall_seconds':time.perf_counter()-started,
            'sampled_child_cpu_seconds':cpu,'aggregate_sampled_peak_rss':peak}
    with (output/(label+'.watch.json')).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    return result

def main():
    phase=sys.argv[1]
    if phase=='check':
        result=run(['check_model.py'],sys.argv[2] if len(sys.argv)>2 else 'MODEL_CHECK',59,59,256*1024**2,HERE)
        print(json.dumps(result));sys.exit(result['exit_code'])
    contract=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    for name,digest in contract['sources'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest()!=digest:raise ValueError('source hash')
    output=HERE/'output';output.mkdir(exist_ok=True)
    if phase=='audit':
        previous=json.loads((output/'WATCH.json').read_text(encoding='utf-8'))
        assert previous['status']=='COMPLETE'
        wall_left=contract['wall_seconds']-previous['wall_seconds']
        cpu_left=contract['cpu_seconds']-previous['cpu_seconds_lower_bound']-previous['supervisor_cpu_seconds']
        if min(wall_left,cpu_left)<=0:raise RuntimeError('NO_AUDIT_BUDGET')
        result=run(['audit.py'],'AUDIT',min(contract['case_seconds'],wall_left),min(contract['case_seconds'],cpu_left),contract['rss_bytes'],output)
        print(json.dumps(result));sys.exit(result['exit_code'])
    with (output/'START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':hashlib.sha256((HERE/'CONTRACT.json').read_bytes()).hexdigest(),'status':'RUNNING'},f)
    started=time.perf_counter();jobs=[];cpu=0.;status='COMPLETE'
    for stage,kind,backend,repeat in contract['order']:
        label=f'{stage}_{kind}_{backend}_{repeat}'
        remaining_wall=contract['wall_seconds']-(time.perf_counter()-started)
        remaining_cpu=contract['cpu_seconds']-cpu-time.process_time()
        if min(remaining_wall,remaining_cpu)<=0:status='BUNDLE_CAP';break
        result=run(['case.py',str(stage),kind,backend,str(repeat)],label,min(remaining_wall,contract['case_seconds']),min(remaining_cpu,contract['case_seconds']),contract['rss_bytes'],output)
        jobs.append(result);cpu+=result['sampled_child_cpu_seconds']
        if result['exit_code']==0:
            case=json.loads((output/label/'RESULT.json').read_text(encoding='utf-8'))
            cpu+=max(0,case['cpu_self_seconds']-result['sampled_child_cpu_seconds'])
        if result['exit_code']!=0:status='STOPPED_CASE_FAILURE';break
        if sum(p.stat().st_size for p in output.rglob('*') if p.is_file())>contract['output_bytes']:status='OUTPUT_CAP';break
        (output/'PROGRESS.json').write_text(json.dumps({'completed':len(jobs),'of':len(contract['order']),'cpu_seconds':cpu}),encoding='utf-8')
        print(json.dumps({'completed':len(jobs),'of':len(contract['order']),'case':label}),flush=True)
    result={'status':status,'jobs':jobs,'cpu_seconds_lower_bound':cpu,'wall_seconds':time.perf_counter()-started,
            'peak_rss':max((r['aggregate_sampled_peak_rss'] for r in jobs),default=0),'supervisor_cpu_seconds':time.process_time()}
    with (output/'WATCH.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':status,'completed':len(jobs),'wall_seconds':result['wall_seconds']}))
    if status!='COMPLETE':sys.exit(1)
if __name__=='__main__':main()
