"""Supplement the live supervisor with recursive output-budget observation."""
import hashlib,json,time
from pathlib import Path
import psutil
BASE=Path(__file__).resolve().parent

def main():
    c=json.loads((BASE/'CONTRACT.json').read_text(encoding='utf-8'))
    owner=json.loads((BASE/'MONITOR_TARGET.json').read_text(encoding='utf-8'))
    root=psutil.Process(owner['pid']);watch=str(BASE/'watch.py').lower()
    if abs(root.create_time()-owner['created'])>1e-3 or not any(str(x).lower()==watch for x in root.cmdline()):raise RuntimeError('OWNER_MISMATCH')
    peak=0;reason=None;own=psutil.Process();began=time.process_time();out=BASE/'output'
    try:
        while True:
            total=sum(p.stat().st_size for p in out.rglob('*') if p.is_file())
            peak=max(peak,total)
            if total>c['disk_bytes']:
                reason='RECURSIVE_DISK_CAP'
                if abs(root.create_time()-owner['created'])>1e-3:raise RuntimeError('PID_REUSED')
                for child in root.children(recursive=True):
                    args=child.cmdline()
                    if any(str(x).lower() in (str(BASE/'campaign.py').lower(),str(BASE/'acquire.py').lower()) for x in args):child.kill()
                break
            if (out/'WATCH.json').exists():break
            if not root.is_running() or root.status()==psutil.STATUS_ZOMBIE:break
            time.sleep(1)
    except psutil.NoSuchProcess:pass
    result={'recursive_output_peak_bytes':peak,'reason':reason,'cpu_seconds':time.process_time()-began,
            'supplements_original_nonrecursive_output_monitor':True,'learning_sources_changed':False,
            'restart':False,'verified_supervisor_pid':owner['pid'],
            'guard_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out/'RECURSIVE_OUTPUT_GUARD.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
if __name__=='__main__':main()
