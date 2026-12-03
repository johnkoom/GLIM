"""Reusable process guard. Telemetry is optional; resource enforcement is not.

No GLIM imports, corpus access, model training, or retry policy lives here.
"""
import json,time,subprocess
from pathlib import Path
import psutil


class Guard:
    def __init__(self,wall_seconds,cpu_seconds,rss_bytes,telemetry=None,poll_seconds=.1):
        self.wall_seconds=float(wall_seconds);self.cpu_seconds=float(cpu_seconds);self.rss_bytes=int(rss_bytes)
        self.telemetry=Path(telemetry) if telemetry is not None else None
        self.poll_seconds=poll_seconds;self.telemetry_errors=[]

    def emit(self,value):
        if self.telemetry is None:return
        try:
            # Append; do not replace a file which a concurrent reader may hold.
            with self.telemetry.open('a',encoding='utf-8') as file:file.write(json.dumps(value)+'\n')
        except OSError as error:
            # Reporting failure must never stop resource supervision.
            if len(self.telemetry_errors)<8:self.telemetry_errors.append(repr(error))

    def run(self,command,stdout_path,stderr_path,sample_hook=None):
        started=time.monotonic();own_start=time.process_time();child=None;process=None;peak=0;child_cpu=0.;reason=None
        exit_code=None;pid=None;cleanup_done=False
        try:
            with Path(stdout_path).open('x',encoding='utf-8') as stdout,Path(stderr_path).open('x',encoding='utf-8') as stderr:
                child=subprocess.Popen(command,stdout=stdout,stderr=stderr);pid=child.pid
                try:process=psutil.Process(pid)
                except psutil.NoSuchProcess:process=None
                while child.poll() is None:
                    if process is not None:
                        try:
                            cpu=process.cpu_times();child_cpu=max(child_cpu,cpu.user+cpu.system)
                            peak=max(peak,process.memory_info().rss+psutil.Process().memory_info().rss)
                        except psutil.NoSuchProcess:pass
                    wall=time.monotonic()-started;own_cpu=time.process_time()-own_start
                    if wall>self.wall_seconds:reason='WALL_CAP'
                    elif child_cpu+own_cpu>self.cpu_seconds:reason='CPU_CAP'
                    elif peak>self.rss_bytes:reason='SAMPLED_RSS_CAP'
                    self.emit({'pid':pid,'wall_seconds':wall,'child_cpu_lower':child_cpu,'peak_rss':peak,'reason':reason})
                    if sample_hook is not None:sample_hook(child)
                    if reason:break
                    time.sleep(self.poll_seconds)
        finally:
            # Includes telemetry-independent exceptions, KeyboardInterrupt and caps.
            if child is not None:
                if child.poll() is None:
                    if process is not None:
                        try:
                            cpu=process.cpu_times();child_cpu=max(child_cpu,cpu.user+cpu.system)
                        except psutil.NoSuchProcess:pass
                    child.kill()
                exit_code=child.wait();cleanup_done=True
        result={'pid':pid,'exit_code':exit_code,'reason':reason,'wall_seconds':time.monotonic()-started,
                'child_cpu_lower':child_cpu,'supervisor_cpu':time.process_time()-own_start,'sampled_peak_rss':peak,
                'cleanup_done':cleanup_done,'telemetry_errors':list(self.telemetry_errors)}
        if result['wall_seconds']>self.wall_seconds:result['reason']=result['reason'] or 'WALL_CAP'
        if child_cpu+result['supervisor_cpu']>self.cpu_seconds:result['reason']=result['reason'] or 'CPU_CAP'
        self.emit({'terminal':result});result['telemetry_errors']=list(self.telemetry_errors)
        return result
