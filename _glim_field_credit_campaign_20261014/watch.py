"""Whole lifecycle supervisor: fresh processes, recursive disk, exact freeze."""
import hashlib,json,random,subprocess,sys,time
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'output'
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(path,data):
    with path.open('x',encoding='utf-8') as f:json.dump(data,f,ensure_ascii=False,indent=2)

def main():
    cp=HERE/'CONTRACT.json';c=json.loads(cp.read_text(encoding='utf-8'))
    assert all(sha(Path(path))==digest for path,digest in c['inputs'].items())
    OUT.mkdir(exist_ok=True);save(OUT/'START.json',{'contract_sha256':sha(cp),'automatic_retry':False})
    started=time.monotonic();own_cpu0=time.process_time();own=psutil.Process();completed_cpu=0.;peak=0;reason=None;jobs=[];child=None
    order=[(n,name) for n in c['stages'] for name in c['cases']];random.Random(c['order_seed']).shuffle(order)
    save(OUT/'ORDER.json',{'order':order,'same_order_for_train_and_evaluate':True})
    try:
        for phase in ('train','evaluate','summarize'):
            if phase=='evaluate':
                freeze={str(path.relative_to(OUT)):sha(path) for path in OUT.rglob('MODEL.bin.gz')}
                assert len(freeze)==len(order);save(OUT/'FREEZE.json',{'models':freeze,'all_models_frozen_before_evaluation':True})
            if phase=='summarize':save(OUT/'JOBS_BEFORE_SUMMARY.json',jobs)
            for stage,name in ([(0,'SUMMARY')] if phase=='summarize' else order):
                marker=f'{phase}_{stage}_{name}';t=time.monotonic();last_cpu=0.;job_peak=0
                (OUT/'PROGRESS.json').write_text(json.dumps({'phase':phase,'stage':stage,'case':name}),encoding='utf-8')
                with (OUT/(marker+'.stdout')).open('x',encoding='utf-8') as sout,(OUT/(marker+'.stderr')).open('x',encoding='utf-8') as serr:
                    command=[sys.executable,'-X','utf8',str(HERE/'summarize.py')] if phase=='summarize' else [sys.executable,'-X','utf8',str(HERE/'case.py'),phase,str(stage),name]
                    child=subprocess.Popen(command,cwd=HERE,stdout=sout,stderr=serr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
                    proc=psutil.Process(child.pid)
                    while child.poll() is None:
                        try:
                            stats=proc.cpu_times();last_cpu=stats.user+stats.system;rss=proc.memory_info().rss;job_peak=max(job_peak,rss);peak=max(peak,rss+own.memory_info().rss)
                        except psutil.NoSuchProcess:break
                        elapsed=time.monotonic()-started;total_cpu=completed_cpu+last_cpu+time.process_time()-own_cpu0
                        disk=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
                        if elapsed>c['wall_seconds']:reason='WALL_CAP'
                        elif total_cpu>c['cpu_seconds']:reason='CPU_CAP'
                        elif rss+own.memory_info().rss>c['memory_bytes']:reason='RSS_CAP'
                        elif disk>c['disk_bytes']:reason='DISK_CAP'
                        elif time.monotonic()-t>c['per_process_wall_seconds']:reason='PROCESS_WALL_CAP'
                        if reason:child.kill();break
                        time.sleep(.05)
                    code=child.wait();completed_cpu+=last_cpu
                jobs.append({'phase':phase,'stage':stage,'case':name,'wall_seconds':time.monotonic()-t,'sampled_child_cpu_seconds':last_cpu,'sampled_child_peak_rss':job_peak,'exit_code':code})
                if reason or code!=0:reason=reason or 'CHILD_EXIT_'+str(code);break
            if reason:break
        if not reason:
            for name,digest in freeze.items():
                if sha(OUT/name)!=digest:reason='MODEL_CHANGED';break
        if not all(sha(Path(path))==digest for path,digest in c['inputs'].items()):reason='INPUT_CHANGED'
    except Exception as error:
        reason='SUPERVISOR_EXCEPTION_'+type(error).__name__
        save(OUT/'SUPERVISOR_ERROR.json',{'type':type(error).__name__,'detail':str(error),'automatic_retry':False})
    finally:
        if child is not None and child.poll() is None:child.kill();child.wait()
    wall=time.monotonic()-started;cpu=completed_cpu+time.process_time()-own_cpu0
    disk=sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    if reason is None and (wall>c['wall_seconds'] or cpu>c['cpu_seconds'] or disk>c['disk_bytes']):reason='FINAL_RESOURCE_CAP'
    save(OUT/'WATCH.json',{'status':'COMPLETE' if reason is None else 'TERMINAL_FAILURE','reason':reason,'wall_seconds':wall,'sampled_cpu_including_supervisor':cpu,'sampled_aggregate_peak_rss':peak,'recursive_output_bytes_before_watch':disk,'jobs':jobs,'automatic_retry':False,'poll_seconds':.05})
    print('CAMPAIGN_'+('COMPLETE' if reason is None else reason))
if __name__=='__main__':main()
