"""Fault-injection software checks. No GLIM models or natural inputs."""
import sys,json,time
from pathlib import Path
import psutil
from guard import Guard
HERE=Path(__file__).resolve().parent;OUT=HERE/'check_output';OUT.mkdir(exist_ok=False)
start=time.perf_counter()


def stopped(pid):
    assert not psutil.pid_exists(pid),f'orphan process {pid}'


# A real filesystem error (directory opened as a file) exercises emit's OSError path.
blocked=OUT/'blocked_telemetry';blocked.mkdir()
g=Guard(5.,5.,512*1024**2,blocked,.02)
r1=g.run([sys.executable,'-c','import time; time.sleep(.15)'],OUT/'normal.stdout',OUT/'normal.stderr')
assert r1['exit_code']==0 and r1['reason'] is None and r1['telemetry_errors'] and r1['cleanup_done'];stopped(r1['pid'])
# Reporting failure cannot disable the wall cap or leave a child alive.
g=Guard(.3,5.,512*1024**2,blocked,.02)
r2=g.run([sys.executable,'-c','import time; time.sleep(10)'],OUT/'cap.stdout',OUT/'cap.stderr')
assert r2['reason']=='WALL_CAP' and r2['telemetry_errors'] and r2['cleanup_done'];stopped(r2['pid'])
# Unexpected exception after spawning still enters finally and reaps the child.
pid=[]
def fault(child):
    pid.append(child.pid);raise RuntimeError('INJECTED_SUPERVISOR_EXCEPTION')
try:
    Guard(5.,5.,512*1024**2,OUT/'events.jsonl',.02).run(
        [sys.executable,'-c','import time; time.sleep(10)'],OUT/'exception.stdout',OUT/'exception.stderr',fault)
except RuntimeError as error:assert str(error)=='INJECTED_SUPERVISOR_EXCEPTION'
else:raise AssertionError('fault not raised')
assert len(pid)==1;stopped(pid[0])
result={'status':'PASS_TELEMETRY_FAILURE_CAP_AND_EXCEPTION_CLEANUP','normal_with_reporting_failure':r1,
        'cap_with_reporting_failure':r2,'exception_child_reaped':pid[0],'natural_documents':0,'model_executions':0,
        'wall_seconds':time.perf_counter()-start}
with (OUT/'RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
print(json.dumps(result))
