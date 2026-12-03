import sys,time,json,subprocess
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
assert not (HERE/'WATCH_REHEARSAL.json').exists()
start=time.perf_counter();peak=0;last_cpu=0.;reason=None
with (HERE/'rehearsal.stdout').open('x',encoding='utf-8') as stdout,(HERE/'rehearsal.stderr').open('x',encoding='utf-8') as stderr:
    child=subprocess.Popen([sys.executable,str(HERE/'rehearsal.py')],stdout=stdout,stderr=stderr)
    process=psutil.Process(child.pid)
    while child.poll() is None:
        try:
            peak=max(peak,process.memory_info().rss+psutil.Process().memory_info().rss)
            times=process.cpu_times();last_cpu=times.user+times.system
        except psutil.NoSuchProcess:pass
        size=sum(p.stat().st_size for p in HERE.iterdir() if p.is_file())
        if time.perf_counter()-start>180 or peak>768*1024**2 or size>32*1024**2:
            reason='RESOURCE_CAP';child.kill();child.wait();break
        time.sleep(.1)
result={'exit_code':child.returncode,'stop_reason':reason,'wall_seconds':time.perf_counter()-start,
        'recorded_child_cpu_lower':last_cpu,'supervisor_cpu':time.process_time(),
        'sampled_combined_peak_rss':peak,'automatic_retry':False}
with (HERE/'WATCH_REHEARSAL.json').open('x',encoding='utf-8') as file:json.dump(result,file,indent=2)
print(json.dumps(result))
