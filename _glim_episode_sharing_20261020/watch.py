"""One-shot bounded supervisor. Watch artifacts are exclusive and preserved."""
import sys,time,json,hashlib,subprocess
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256((HERE/p).read_bytes()).hexdigest()==h for p,h in c['sources'].items())
    OUT.mkdir(exist_ok=True);phase=sys.argv[1]
    if phase=='run':
        with (OUT/'START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':hashlib.sha256((HERE/'CONTRACT.json').read_bytes()).hexdigest()},f)
        commands=[(['prepare'],'PREPARE')]
        commands += [(['fit',kind,str(seed)],f'FIT_{kind}_{seed}') for kind,seed in c['fit_order']]
        commands += [(['evaluate',name,kind],f'EVAL_{name}_{kind}') for name,kind in c['evaluation_order']]
        prior_cpu=prior_wall=0.
    else:
        assert phase=='audit';prior=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert prior['status']=='COMPLETE'
        commands=[(['audit'],'AUDIT')];prior_cpu=prior['child_cpu_seconds_lower_bound']+prior['supervisor_cpu_seconds'];prior_wall=prior['wall_seconds']
    start=time.perf_counter();parent=time.process_time();used=0.;peak=0;status='COMPLETE';jobs=[]
    for args,label in commands:
        stdout=(OUT/(label+'.stdout')).open('x',encoding='utf-8');stderr=(OUT/(label+'.stderr')).open('x',encoding='utf-8')
        before=time.perf_counter();parent_before=time.process_time();sample=0.;job_peak=0;reason=None
        wall_remaining=c['wall_seconds']-prior_wall-(before-start)
        cpu_remaining=c['cpu_seconds']-prior_cpu-used-(parent_before-parent)
        if min(wall_remaining,cpu_remaining)<=0:status='BUNDLE_CAP';stdout.close();stderr.close();break
        cap=c['audit_seconds'] if phase=='audit' else c['case_seconds']
        process=subprocess.Popen([sys.executable,'campaign.py',*args],cwd=HERE,stdout=stdout,stderr=stderr);child=psutil.Process(process.pid);last_size=0.
        while process.poll() is None:
            try:
                ct=child.cpu_times();sample=max(sample,ct.user+ct.system)
                rss=child.memory_info().rss+psutil.Process().memory_info().rss;job_peak=max(job_peak,rss)
                elapsed=time.perf_counter()-before
                if elapsed>min(cap,wall_remaining):reason='WALL_CAP'
                elif sample+time.process_time()-parent_before>min(cap,cpu_remaining):reason='CPU_CAP'
                elif rss>c['rss_bytes']:reason='RSS_CAP'
                if elapsed-last_size>=2:
                    last_size=elapsed
                    if sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['output_bytes']:reason='OUTPUT_CAP'
                if reason:process.kill();break
            except psutil.NoSuchProcess:break
            time.sleep(.1)
        code=process.wait();stdout.close();stderr.close()
        if code==0:
            path=OUT/'PREPARE.json' if label=='PREPARE' else OUT/'AUDIT_RESULT.json' if label=='AUDIT' else OUT/label.removeprefix('FIT_')/'FIT.json' if label.startswith('FIT_') else OUT/label/'RESULT.json'
            result=json.loads(path.read_text(encoding='utf-8'));sample=max(sample,result['cpu_self_seconds'])
        job={'label':label,'exit_code':code,'reason':reason,'started_perf_counter':before,'wall_seconds':time.perf_counter()-before,'child_cpu_seconds_lower_bound':sample,'peak_sampled_aggregate_rss':job_peak}
        used+=sample;peak=max(peak,job_peak);jobs.append(job)
        with (OUT/(label+'.watch.json')).open('x',encoding='utf-8') as f:json.dump(job,f,indent=2)
        if code!=0 or reason:status='STOPPED';break
        (OUT/'PROGRESS.json').write_text(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands)}),encoding='utf-8')
        print(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands),'case':label}),flush=True)
    result={'status':status,'phase':phase,'jobs':jobs,'wall_seconds':time.perf_counter()-start,'child_cpu_seconds_lower_bound':used,'supervisor_cpu_seconds':time.process_time()-parent,'peak_sampled_aggregate_rss':peak}
    with (OUT/('WATCH.json' if phase=='run' else 'AUDIT_WATCH.json')).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':status,'wall_seconds':result['wall_seconds']}),flush=True)
    if status!='COMPLETE':sys.exit(1)
if __name__=='__main__':main()
