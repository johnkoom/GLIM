"""Resource supervisor with recorded parent CPU and low-frequency output checks."""
import sys,json,time,subprocess,hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    out=HERE/'output';out.mkdir(exist_ok=True)
    assert all(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h for p,h in c['sources'].items())
    phase=sys.argv[1]
    if phase=='run':
        with (out/'START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':hashlib.sha256((HERE/'CONTRACT.json').read_bytes()).hexdigest()},f)
        commands=[(['case.py',*map(str,row)],'_'.join(map(str,row))) for row in c['order']]
        cpu_used=0.;wall_used=0.
    else:
        assert phase=='audit'
        prior=json.loads((out/'WATCH.json').read_text(encoding='utf-8'));assert prior['status']=='COMPLETE'
        commands=[(['audit.py'],'AUDIT')]
        cpu_used=prior['child_cpu_seconds_lower_bound']+prior['supervisor_cpu_seconds'];wall_used=prior['wall_seconds']
    start=time.perf_counter();parent=time.process_time();jobs=[];peak=0;status='COMPLETE'
    for args,label in commands:
        stdout=(out/(label+'.stdout')).open('x',encoding='utf-8');stderr=(out/(label+'.stderr')).open('x',encoding='utf-8')
        before=time.perf_counter();before_cpu=time.process_time();sample_cpu=0.;job_peak=0;reason=None
        remaining_wall=c['wall_seconds']-wall_used-(before-start)
        remaining_cpu=c['cpu_seconds']-cpu_used-(before_cpu-parent)
        if min(remaining_wall,remaining_cpu)<=0:
            stdout.close();stderr.close();status='BUNDLE_CAP';break
        p=subprocess.Popen([sys.executable,*args],cwd=HERE,stdout=stdout,stderr=stderr);process=psutil.Process(p.pid)
        last_size_check=0.
        process_cap=c.get('audit_seconds',c['case_seconds']) if phase=='audit' else c['case_seconds']
        while p.poll() is None:
            try:
                ct=process.cpu_times();sample_cpu=max(sample_cpu,ct.user+ct.system)
                rss=process.memory_info().rss+psutil.Process().memory_info().rss;job_peak=max(job_peak,rss)
                elapsed=time.perf_counter()-before
                if elapsed>min(process_cap,remaining_wall):reason='WALL_CAP'
                elif sample_cpu+time.process_time()-before_cpu>min(process_cap,remaining_cpu):reason='CPU_CAP'
                elif rss>c['rss_bytes']:reason='RSS_CAP'
                if elapsed-last_size_check>=2:
                    last_size_check=elapsed
                    if sum(x.stat().st_size for x in out.rglob('*') if x.is_file())>c['output_bytes']:reason='OUTPUT_CAP'
                if reason:p.kill();break
            except psutil.NoSuchProcess:break
            time.sleep(.1)
        code=p.wait();stdout.close();stderr.close()
        job={'label':label,'exit_code':code,'reason':reason,'started_perf_counter':before,
             'wall_seconds':time.perf_counter()-before,'sampled_child_cpu_seconds':sample_cpu,'sampled_aggregate_peak_rss':job_peak}
        if code==0:
            artifact=out/label/'RESULT.json' if phase=='run' else out/'AUDIT_RESULT.json'
            r=json.loads(artifact.read_text(encoding='utf-8'))
            sample_cpu=max(sample_cpu,r['cpu_self_seconds']);job['recorded_child_cpu_lower_bound']=sample_cpu
        cpu_used+=sample_cpu;peak=max(peak,job_peak);jobs.append(job)
        with (out/(label+'.watch.json')).open('x',encoding='utf-8') as f:json.dump(job,f,indent=2)
        if code!=0 or reason:status='STOPPED';break
        if sum(x.stat().st_size for x in out.rglob('*') if x.is_file())>c['output_bytes']:status='OUTPUT_CAP';break
        (out/'PROGRESS.json').write_text(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands)}),encoding='utf-8')
        print(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands),'case':label}),flush=True)
    value={'status':status,'phase':phase,'jobs':jobs,'wall_seconds':time.perf_counter()-start,
           'child_cpu_seconds_lower_bound':cpu_used-(0 if phase=='run' else prior['child_cpu_seconds_lower_bound']+prior['supervisor_cpu_seconds']),
           'supervisor_cpu_seconds':time.process_time()-parent,'peak_rss':peak}
    with (out/('WATCH.json' if phase=='run' else 'AUDIT_WATCH.json')).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    print(json.dumps({'status':status,'wall_seconds':value['wall_seconds']}))
    if status!='COMPLETE':sys.exit(1)
if __name__=='__main__':main()
