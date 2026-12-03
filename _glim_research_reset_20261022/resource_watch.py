import subprocess,time,json,sys
from pathlib import Path
import psutil
here=Path(__file__).resolve().parent
watch=here/'RESOURCE_WATCH.json'
if watch.exists():raise RuntimeError('Preserve prior execution')
start=time.perf_counter();peak=0;reason=None
with (here/'RESOURCE.stdout').open('x',encoding='utf-8') as stdout,(here/'RESOURCE.stderr').open('x',encoding='utf-8') as stderr:
    child=subprocess.Popen([sys.executable,str(here/'resource_rehearsal.py')],stdout=stdout,stderr=stderr)
    process=psutil.Process(child.pid)
    while child.poll() is None:
        try:peak=max(peak,process.memory_info().rss)
        except psutil.NoSuchProcess:pass
        size=sum(p.stat().st_size for p in (here/'resource_output').glob('*') if p.is_file())
        if time.perf_counter()-start>180 or peak>1024**3 or size>32*1024**2:
            reason='RESOURCE_CAP';child.kill();child.wait();break
        time.sleep(.1)
result={'exit_code':child.returncode,'stop_reason':reason,'wall_seconds':time.perf_counter()-start,'sampled_peak_rss':peak}
watch.write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
