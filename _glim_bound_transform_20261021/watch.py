"""Capped sequential campaign supervisor; no automatic restart."""
import sys,json,time,hashlib,subprocess
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(hashlib.sha256((HERE/n).read_bytes()).hexdigest()==h for n,h in c['sources'].items())
    OUT.mkdir(exist_ok=True);phase=sys.argv[1]
    if phase=='run':
        with (OUT/'START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':hashlib.sha256((HERE/'CONTRACT.json').read_bytes()).hexdigest()},f)
        commands=[]
        for seed in c['seeds']:
            for index in range(4):commands.append((['campaign.py','fold',str(seed),str(index)],f'FOLD_{seed}_{index}',c['fold_seconds']))
        commands.append((['campaign.py','final_prepare'],'FINAL_PREPARE',c['prepare_seconds']))
        for seed in c['seeds']:
            for kind in c['kinds']:commands.append((['campaign.py','fit',kind,str(seed)],f'FIT_{kind}_{seed}',c['fit_seconds']))
        for name,kind in c['evaluation_order']:commands.append((['campaign.py','evaluate',name,kind],f'EVAL_{name}_{kind}',c['evaluation_seconds']))
        previous_wall=previous_cpu=0.
    else:
        assert phase=='audit';prior=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));assert prior['status']=='COMPLETE'
        previous_wall=prior['wall_seconds'];previous_cpu=prior['child_cpu_seconds_lower_bound']+prior['supervisor_cpu_seconds'];commands=[(['audit.py'],'AUDIT',c['audit_seconds'])]
    start=time.perf_counter();parent=time.process_time();used=0.;peak=0;status='COMPLETE';jobs=[]
    for args,label,cap in commands:
        stdout=(OUT/(label+'.stdout')).open('x',encoding='utf-8');stderr=(OUT/(label+'.stderr')).open('x',encoding='utf-8')
        before=time.perf_counter();before_cpu=time.process_time();sample=0.;job_peak=0;reason=None
        remaining_wall=c['wall_seconds']-previous_wall-(before-start);remaining_cpu=c['cpu_seconds']-previous_cpu-used-(before_cpu-parent)
        if min(remaining_wall,remaining_cpu)<=0:status='BUNDLE_CAP';stdout.close();stderr.close();break
        p=subprocess.Popen([sys.executable,*args],cwd=HERE,stdout=stdout,stderr=stderr);child=psutil.Process(p.pid);last_size=0.
        while p.poll() is None:
            try:
                ct=child.cpu_times();sample=max(sample,ct.user+ct.system);rss=child.memory_info().rss+psutil.Process().memory_info().rss;job_peak=max(job_peak,rss)
                elapsed=time.perf_counter()-before
                if elapsed>min(cap,remaining_wall):reason='WALL_CAP'
                elif sample+time.process_time()-before_cpu>min(cap,remaining_cpu):reason='CPU_CAP'
                elif rss>c['rss_bytes']:reason='RSS_CAP'
                if elapsed-last_size>=2:
                    last_size=elapsed
                    if sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())>c['output_bytes']:reason='OUTPUT_CAP'
                if reason:p.kill();break
            except psutil.NoSuchProcess:break
            time.sleep(.1)
        code=p.wait();stdout.close();stderr.close()
        if code==0:
            artifact=OUT/'AUDIT_RESULT.json' if label=='AUDIT' else OUT/'FINAL_PREPARE.json' if label=='FINAL_PREPARE' else OUT/label.removeprefix('FIT_')/'FIT.json' if label.startswith('FIT_') else OUT/label/'RESULT.json'
            result=json.loads(artifact.read_text(encoding='utf-8'));sample=max(sample,result['cpu_self_seconds'])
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
