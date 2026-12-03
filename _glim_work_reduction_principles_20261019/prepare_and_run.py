"""One bounded diagnostic invocation, no automatic retries."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone
import psutil
ROOT=Path(__file__).resolve().parent;WORK=ROOT.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
codec=WORK/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json'
inputs=[codec,WORK/'_glim_field_credit_campaign_20261014/field_credit.py',
        WORK/'GLIM_필드충분통계_B123_정확성과직접비트대조_2026-10-07.md',
        WORK/'GLIM_문맥별공동증거_학습효율_CPU결과_2026-09-22.md',
        WORK/'GLIM_3개원리_교차검토와_문맥공유학습_CPU결과_2026-09-23.md']
lock={'created_utc':datetime.now(timezone.utc).isoformat(),'codec':str(codec),
      'inputs':{str(p):sha(p) for p in inputs},
      'sources':{p.name:sha(p) for p in ROOT.iterdir() if p.suffix in ('.md','.py')},
      'cap':{'wall_seconds':20,'cpu_seconds':20,'rss_bytes':256*1024**2},'natural_runs':0}
with (ROOT/'LOCK.json').open('x',encoding='utf-8') as f:json.dump(lock,f,indent=2)
start=time.perf_counter();parent_start=time.process_time();peak=0;cpu=0.;reason=None
with (ROOT/'check.stdout').open('x',encoding='utf-8') as out,(ROOT/'check.stderr').open('x',encoding='utf-8') as err:
    p=subprocess.Popen([sys.executable,str(ROOT/'check.py')],cwd=ROOT,stdout=out,stderr=err)
    child=psutil.Process(p.pid)
    while p.poll() is None:
        try:
            ct=child.cpu_times();cpu=max(cpu,ct.user+ct.system)
            peak=max(peak,child.memory_info().rss+psutil.Process().memory_info().rss)
            if time.perf_counter()-start>20:reason='WALL_CAP'
            elif cpu+time.process_time()-parent_start>20:reason='CPU_CAP'
            elif peak>256*1024**2:reason='RSS_CAP'
            if reason:p.kill();break
        except psutil.NoSuchProcess:break
        time.sleep(.02)
    code=p.wait()
result={'exit_code':code,'reason':reason,'wall_seconds':time.perf_counter()-start,
        'sampled_child_cpu_seconds':cpu,'supervisor_cpu_seconds':time.process_time()-parent_start,
        'sampled_aggregate_peak_rss_bytes':peak,'natural_training_runs':0,'auto_reruns':0}
with (ROOT/'WATCH.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result));sys.exit(code)
