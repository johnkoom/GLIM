import sys,json,hashlib,time,subprocess
from pathlib import Path
import psutil
OUT=Path(__file__).resolve().parent;HERE=OUT.parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
w=json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'));a=json.loads((OUT/'AUDIT_WATCH.json').read_text(encoding='utf-8'))
assert w['status']==a['status']=='COMPLETE'
wall_left=c['wall_seconds']-w['wall_seconds']-a['wall_seconds']
cpu_left=c['cpu_seconds']-sum(x['child_cpu_seconds_lower_bound']+x['supervisor_cpu_seconds'] for x in (w,a))
assert min(wall_left,cpu_left)>60
paths=[OUT/'headroom.py',OUT/'HEADROOM_CONTRACT.md',HERE/'core.py',HERE/'CONTRACT.json',Path(c['documents']),OUT/'AUDIT_RESULT.json',OUT/'128_GLIM_FULL_1103_0/MODEL.pkl.gz',OUT/'128_GLIM_BASE_1103_0/PROBABILITIES.pkl.gz']
with (OUT/'HEADROOM_LOCK.json').open('x',encoding='utf-8') as f:json.dump({'inputs':{str(p):sha(p) for p in paths}},f,indent=2)
start=time.perf_counter();parent=time.process_time();cpu=0.;peak=0;reason=None
with (OUT/'HEADROOM.stdout').open('x',encoding='utf-8') as out,(OUT/'HEADROOM.stderr').open('x',encoding='utf-8') as err:
    p=subprocess.Popen([sys.executable,str(OUT/'headroom.py')],cwd=HERE,stdout=out,stderr=err);child=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            t=child.cpu_times();cpu=max(cpu,t.user+t.system)
            peak=max(peak,child.memory_info().rss+psutil.Process().memory_info().rss)
            if time.perf_counter()-start>60:reason='WALL_CAP'
            elif cpu+time.process_time()-parent>60:reason='CPU_CAP'
            elif peak>c['rss_bytes']:reason='RSS_CAP'
            if reason:p.kill();break
        except psutil.NoSuchProcess:break
        time.sleep(.1)
    code=p.wait()
if code==0:cpu=max(cpu,json.loads((OUT/'HEADROOM.json').read_text(encoding='utf-8'))['cpu_self_seconds'])
result={'exit_code':code,'reason':reason,'wall_seconds':time.perf_counter()-start,'child_cpu_seconds_lower_bound':cpu,'supervisor_cpu_seconds':time.process_time()-parent,'peak_rss':peak}
with (OUT/'HEADROOM_WATCH.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result));sys.exit(code)
