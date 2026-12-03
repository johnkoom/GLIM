"""One-shot serial supervisor with measured cumulative resource bounds."""
import sys,json,time,subprocess,hashlib
from pathlib import Path
import psutil
HERE=Path(__file__).resolve().parent;OUT=HERE/'campaign_output'

def main():
    import campaign
    c=campaign.config();contract_hash=campaign.sha(HERE/'CONTRACT.json');lock_hash=campaign.sha(HERE/'LOCK.json');OUT.mkdir(exist_ok=False)
    (OUT/'START.json').write_text(json.dumps({'utc':time.time(),'source_manifest':c['sources']}),encoding='utf-8')
    start=time.perf_counter();own_start=time.process_time();child_cpu=0.;peak=0;completed=[];stopped=None
    jobs=[['prepare']]+[['fit',a] for a in campaign.ARMS]+[['evaluate',a] for a in campaign.ARMS]+[['audit'],['report']]
    for index,job in enumerate(jobs):
        before=time.perf_counter();name='_'.join(job);last_cpu=0.
        with (OUT/f'{name}.stdout').open('x',encoding='utf-8') as stdout,(OUT/f'{name}.stderr').open('x',encoding='utf-8') as stderr:
            child=subprocess.Popen([sys.executable,str(HERE/'campaign.py'),*job],stdout=stdout,stderr=stderr)
            process=psutil.Process(child.pid)
            while child.poll() is None:
                try:
                    peak=max(peak,process.memory_info().rss+psutil.Process().memory_info().rss)
                    ct=process.cpu_times();last_cpu=ct.user+ct.system
                except psutil.NoSuchProcess:pass
                wall=time.perf_counter()-start;cpu=child_cpu+last_cpu+time.process_time()-own_start
                size=sum(p.stat().st_size for p in OUT.iterdir() if p.is_file())
                if wall>c['wall_cap'] or cpu>c['cpu_cap'] or peak>c['rss_cap'] or size>c['output_cap'] or (job[0]=='fit' and (time.perf_counter()-before>1200 or last_cpu>1200)):
                    stopped='RESOURCE_CAP';child.kill();child.wait();break
                (OUT/'LIVE.json').write_text(json.dumps({'job':name,'completed':completed,'wall_seconds':wall,'recorded_cpu_lower':cpu,'peak_rss':peak}),encoding='utf-8')
                time.sleep(.5)
        child_cpu+=last_cpu
        if child.returncode!=0:
            stopped=stopped or 'CHILD_ERROR';break
        completed.append(name)
    hashes_ok=(all(campaign.sha(HERE/p)==h for p,h in c['sources'].items()) and all(campaign.sha(p)==h for p,h in c['inputs'].items())
               and campaign.sha(HERE/'CONTRACT.json')==contract_hash and campaign.sha(HERE/'LOCK.json')==lock_hash)
    if not hashes_ok:
        stopped='INVALID_HASH_CHANGE'
        result_path=OUT/'RESULT.json'
        if result_path.exists():result_path.rename(OUT/'UNVALIDATED_BEFORE_HASH_FAILURE.json')
    result={'status':stopped or 'COMPLETE','completed':completed,'wall_seconds':time.perf_counter()-start,
            'child_cpu_lower':child_cpu,'supervisor_cpu':time.process_time()-own_start,'sampled_peak_rss':peak,'hashes_unchanged':hashes_ok,
            'cost_limitations':'sampled child CPU is a lower bound; prep and historical prior costs are separate'}
    (OUT/'WATCH.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print(json.dumps(result))
if __name__=='__main__':main()
