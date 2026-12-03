import sys,time,json,subprocess,hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024**2),b''):h.update(block)
    return h.hexdigest()
def main():
    phase=sys.argv[1];assert phase in ('run','audit')
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8-sig'));OUT.mkdir(exist_ok=True)
    assert all(sha(HERE/n)==h for n,h in c['sources'].items())
    assert all(sha(p)==h for p,h in c['inputs'].items())
    marker='START.json' if phase=='run' else 'AUDIT_START.json'
    with (OUT/marker).open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(HERE/'CONTRACT.json'),'phase':phase},f)
    prior=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8-sig')) if phase=='audit' else None
    if prior is not None:assert prior['status']=='COMPLETE'
    used_wall=c['preparation_wall_seconds']+(prior['wall_seconds'] if prior else 0.)
    used_cpu=c['preparation_cpu_lower_bound']+(prior['child_cpu_lower_bound']+prior['supervisor_cpu'] if prior else 0.)
    commands=[]
    if phase=='run':
        for seed in c['seeds']:
            for i in range(4):commands.append((f'META_{seed}_{i}',['campaign.py','meta',str(seed),str(i)],c['meta_seconds'],OUT/f'META_{seed}_{i}/RESULT.json'))
        commands.append(('FINAL',['campaign.py','final'],c['final_seconds'],OUT/'FINAL_RESULT.json'))
        for name in c['names']:commands.append((f'FIT_{name}',['campaign.py','fit',name],c['fit_seconds'],OUT/f'FIT_{name}/RESULT.json'))
        for name,codec in c['evaluation_order']:commands.append((f'EVAL_{name}_{codec}',['campaign.py','evaluate',name,codec],c['evaluation_seconds'],OUT/f'EVAL_{name}_{codec}/RESULT.json'))
    else:commands=[('AUDIT',['audit.py'],c['audit_seconds'],OUT/'AUDIT_RESULT.json')]
    start=time.perf_counter();parent=time.process_time();jobs=[];child_cpu=0.;peak=0;status='COMPLETE'
    for label,args,cap,artifact in commands:
        wall_left=c['wall_seconds']-used_wall-(time.perf_counter()-start);cpu_left=c['cpu_seconds']-used_cpu-child_cpu-(time.process_time()-parent)
        if min(wall_left,cpu_left)<=0:status='BUNDLE_CAP';break
        before=time.perf_counter();before_parent=time.process_time();sample=0.;job_peak=0;reason=None
        stdout=(OUT/f'{label}.stdout').open('x');stderr=(OUT/f'{label}.stderr').open('x')
        p=subprocess.Popen([sys.executable,*args],cwd=HERE,stdout=stdout,stderr=stderr);child=psutil.Process(p.pid);last_size=0.
        while p.poll() is None:
            try:
                ct=child.cpu_times();sample=max(sample,ct.user+ct.system)
                rss=child.memory_info().rss+psutil.Process().memory_info().rss;job_peak=max(job_peak,rss);elapsed=time.perf_counter()-before
                if elapsed>min(cap,wall_left):reason='WALL_CAP'
                elif sample+time.process_time()-before_parent>min(cap,cpu_left):reason='CPU_CAP'
                elif rss>c['rss_bytes']:reason='RSS_CAP'
                if elapsed-last_size>=2:
                    last_size=elapsed
                    if sum(q.stat().st_size for q in OUT.rglob('*') if q.is_file())>c['output_bytes']:reason='OUTPUT_CAP'
                if reason:p.kill();break
            except psutil.NoSuchProcess:break
            time.sleep(.1)
        code=p.wait();stdout.close();stderr.close()
        if code==0:
            result=json.loads(artifact.read_text(encoding='utf-8-sig'));sample=max(sample,result['cpu_self_seconds'])
        job={'label':label,'exit_code':code,'reason':reason,'wall_seconds':time.perf_counter()-before,'child_cpu_lower_bound':sample,'peak_sampled_aggregate_rss':job_peak}
        jobs.append(job);child_cpu+=sample;peak=max(peak,job_peak)
        with (OUT/f'{label}.watch.json').open('x',encoding='utf-8') as f:json.dump(job,f,indent=2)
        if code or reason:status='STOPPED';break
        (OUT/'PROGRESS.json').write_text(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands)}),encoding='utf-8')
        print(json.dumps({'phase':phase,'completed':len(jobs),'of':len(commands),'case':label}),flush=True)
    result={'status':status,'phase':phase,'jobs':jobs,'wall_seconds':time.perf_counter()-start,'child_cpu_lower_bound':child_cpu,'supervisor_cpu':time.process_time()-parent,'peak_sampled_aggregate_rss':peak}
    with (OUT/('WATCH.json' if phase=='run' else 'AUDIT_WATCH.json')).open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({'status':status,'wall_seconds':result['wall_seconds']}),flush=True)
    sys.exit(0 if status=='COMPLETE' else 1)
if __name__=='__main__':main()
