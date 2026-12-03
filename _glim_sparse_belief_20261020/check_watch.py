import time,json,sys,subprocess
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
assert not (HERE/'CHECK_WATCH.json').exists()
start=time.perf_counter();parent=time.process_time();cpu=0.;peak=0;reason=None
with (HERE/'check.stdout').open('x',encoding='utf-8') as out,(HERE/'check.stderr').open('x',encoding='utf-8') as err:
    p=subprocess.Popen([sys.executable,str(HERE/'check.py')],cwd=HERE,stdout=out,stderr=err);process=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            t=process.cpu_times();cpu=max(cpu,t.user+t.system);peak=max(peak,process.memory_info().rss+psutil.Process().memory_info().rss)
            if time.perf_counter()-start>60:reason='WALL_CAP'
            elif cpu+time.process_time()-parent>60:reason='CPU_CAP'
            elif peak>1024**3:reason='RSS_CAP'
            if reason:p.kill();break
        except psutil.NoSuchProcess:break
        time.sleep(.1)
    code=p.wait()
if code==0:cpu=max(cpu,json.loads((HERE/'CHECK.json').read_text(encoding='utf-8'))['child_cpu_seconds'])
r={'exit_code':code,'reason':reason,'wall_seconds':time.perf_counter()-start,'child_cpu_lower_bound':cpu,'supervisor_cpu_seconds':time.process_time()-parent,'sampled_aggregate_peak_rss':peak}
with (HERE/'CHECK_WATCH.json').open('x',encoding='utf-8') as f:json.dump(r,f,indent=2)
print(json.dumps(r));sys.exit(code)
