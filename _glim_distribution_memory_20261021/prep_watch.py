import sys,time,json,hashlib,subprocess
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
def main():
    name=sys.argv[1];assert name in ('check_snapshots','check_learning','check_archive','check_codecs','check_audit')
    def write(suffix,value):
        with (HERE/f'{name}_{suffix}.json').open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
    write('START',{'sources':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')},'cap_seconds':120,'rss_bytes':768*1024**2,'total_preparation_seconds':600})
    previous=[json.loads(p.read_text(encoding='utf-8-sig')) for p in HERE.glob('*_WATCH.json')]
    used_wall=sum(r['wall_seconds'] for r in previous);used_cpu=sum(r['child_cpu_lower_bound']+r['supervisor_cpu'] for r in previous)
    wall_cap=min(120,600-used_wall);cpu_cap=min(120,600-used_cpu)
    assert wall_cap>0 and cpu_cap>0
    stdout=(HERE/f'{name}.stdout').open('x');stderr=(HERE/f'{name}.stderr').open('x')
    start=time.perf_counter();parent=time.process_time();p=subprocess.Popen([sys.executable,str(HERE/f'{name}.py')],cwd=HERE,stdout=stdout,stderr=stderr);child=psutil.Process(p.pid)
    peak=0;cpu=0.;reason=None
    while p.poll() is None:
        try:
            ct=child.cpu_times();cpu=max(cpu,ct.user+ct.system)
            rss=child.memory_info().rss+psutil.Process().memory_info().rss;peak=max(peak,rss)
            if time.perf_counter()-start>wall_cap:reason='WALL_CAP'
            elif cpu+time.process_time()-parent>cpu_cap:reason='CPU_CAP'
            elif rss>768*1024**2:reason='RSS_CAP'
            elif sum(q.stat().st_size for q in HERE.rglob('*') if q.is_file())>512*1024**2:reason='OUTPUT_CAP'
            if reason:p.kill();break
        except psutil.NoSuchProcess:break
        time.sleep(.1)
    code=p.wait();stdout.close();stderr.close()
    artifact=HERE/(name.upper()+'.json')
    if code==0:
        data=json.loads(artifact.read_text(encoding='utf-8-sig'));cpu=max(cpu,data['cpu_seconds'])
    result={'status':'COMPLETE' if code==0 and reason is None else 'STOPPED','exit_code':code,'reason':reason,'wall_seconds':time.perf_counter()-start,'child_cpu_lower_bound':cpu,'supervisor_cpu':time.process_time()-parent,'peak_sampled_aggregate_rss':peak}
    write('WATCH',result);print(json.dumps(result));sys.exit(0 if result['status']=='COMPLETE' else 1)
if __name__=='__main__':main()
