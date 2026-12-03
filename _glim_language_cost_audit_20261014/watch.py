"""One bounded audit; aggregate own+child cost, recursive disk guard."""
import hashlib,json,subprocess,sys,time
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent
OUT=HERE/'output'
def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    for path,digest in c['inputs'].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest
    OUT.mkdir(exist_ok=True)
    with (OUT/'START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':hashlib.sha256((HERE/'CONTRACT.json').read_bytes()).hexdigest(),'automatic_retry':False},f)
    start=time.monotonic();cpu0=time.process_time();own=psutil.Process();peak=0;last_cpu=0;reason=None
    with (OUT/'stdout').open('x',encoding='utf-8') as sout,(OUT/'stderr').open('x',encoding='utf-8') as serr:
        child=subprocess.Popen([sys.executable,'-X','utf8',str(HERE/'audit.py')],stdout=sout,stderr=serr,cwd=HERE,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        proc=psutil.Process(child.pid)
        while child.poll() is None:
            try:
                stats=proc.cpu_times();last_cpu=stats.user+stats.system
                rss=proc.memory_info().rss+own.memory_info().rss;peak=max(peak,rss)
            except psutil.NoSuchProcess:break
            if time.monotonic()-start>c['wall_seconds']:reason='WALL_CAP'
            elif last_cpu+time.process_time()-cpu0>c['cpu_seconds']:reason='CPU_CAP'
            elif rss>c['memory_bytes']:reason='RSS_CAP'
            elif sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())>c['disk_bytes']:reason='DISK_CAP'
            if reason:child.kill();break
            time.sleep(.05)
        code=child.wait()
    if code and reason is None:reason='CHILD_EXIT_'+str(code)
    wall=time.monotonic()-start;cpu=last_cpu+time.process_time()-cpu0
    if reason is None and (wall>c['wall_seconds'] or cpu>c['cpu_seconds']):reason='FINAL_RESOURCE_CAP'
    if reason is None and not (OUT/'RESULT.json').exists():reason='RESULT_MISSING'
    with (OUT/'WATCH.json').open('x',encoding='utf-8') as f:
        json.dump({'status':'COMPLETE' if reason is None else 'TERMINAL_FAILURE','reason':reason,'wall_seconds':wall,'sampled_cpu_including_supervisor':cpu,'sampled_aggregate_peak_rss':peak,'poll_seconds':.05,'automatic_retry':False},f,indent=2)
    print('AUDIT_'+('COMPLETE' if reason is None else reason))
if __name__=='__main__':main()
