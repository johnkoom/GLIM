"""Pin public new-page revisions without reading article text or model scores."""
import time,json,hashlib
from pathlib import Path
from datetime import datetime,timezone
import requests
HERE=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):
    with (HERE/name).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2)
def main():
    start=time.perf_counter();cpu=time.process_time();calls=0;received=0
    write('START.json',{'source_sha256':sha(__file__),'protocol_sha256':sha(HERE/'PROTOCOL.md'),'created_utc':datetime.now(timezone.utc).isoformat(),'max_calls':30,'wall_cap_seconds':180,'byte_cap':16*1024**2})
    session=requests.Session();session.headers['User-Agent']='GLIM-Research-Corpus/1.0 (local research client)'
    def get(params):
        nonlocal calls,received
        remaining=180-(time.perf_counter()-start)
        if calls>=30 or remaining<=0:raise RuntimeError('ACQUISITION_CAP')
        calls+=1;params={'action':'query','format':'json','formatversion':2,'maxlag':5,**params}
        response=session.get('https://ko.wikipedia.org/w/api.php',params=params,timeout=min(20,remaining),stream=True)
        response.raise_for_status();parts=[]
        for part in response.iter_content(65536):
            received+=len(part)
            if received>16*1024**2:raise RuntimeError('BYTE_CAP')
            parts.append(part)
        raw=b''.join(parts)
        with (HERE/f'RESPONSE_{calls:02}.json').open('xb') as f:f.write(raw)
        data=json.loads(raw)
        write(f'REQUEST_{calls:02}.json',{'url':response.url,'response_sha256':hashlib.sha256(raw).hexdigest(),'received_utc':datetime.now(timezone.utc).isoformat()})
        if 'error' in data:raise RuntimeError('API_ERROR_'+str(data['error']))
        time.sleep(.2);return data
    try:
        changes=[];continuation={}
        while len(changes)<1000:
            data=get({'list':'recentchanges','rctype':'new','rcnamespace':0,'rcstart':'2026-10-21T09:17:24Z','rcend':'2026-10-15T00:00:00Z','rclimit':min(500,1000-len(changes)),'rcprop':'ids|timestamp|title',**continuation})
            changes.extend(data['query']['recentchanges'])
            if 'continue' not in data:break
            continuation=data['continue']
        creation={row['pageid']:row for row in changes if row.get('pageid',0)>0}
        ids=sorted(creation);current={}
        for offset in range(0,len(ids),50):
            data=get({'pageids':'|'.join(map(str,ids[offset:offset+50])),'prop':'info|revisions|pageprops','inprop':'url','rvprop':'ids|timestamp|sha1'})
            for row in data['query']['pages']:
                if row.get('missing') or row.get('redirect') or row.get('ns')!=0 or not row.get('revisions') or 'disambiguation' in row.get('pageprops',{}):continue
                current[row['pageid']]=row
        pool=[]
        for identity,row in current.items():
            r=row['revisions'][0];created=creation[identity]
            pool.append({'pageid':identity,'title':row['title'],'creation_log_timestamp':created['timestamp'],'creation_revision_id':created.get('revid'),'revision_id':r['revid'],'revision_timestamp':r['timestamp'],'revision_sha1':r.get('sha1'),'url':row['fullurl'],'revision_url':f'https://ko.wikipedia.org/w/index.php?oldid={r["revid"]}','history_url':f'https://ko.wikipedia.org/w/index.php?curid={identity}&action=history','selection_hash':hashlib.sha256(f'20261021:{identity}:{r["revid"]}'.encode()).hexdigest(),'license':'CC-BY-SA-4.0'})
        pool.sort(key=lambda r:r['selection_hash'])
        write('CANDIDATES.json',pool)
        result={'status':'METADATA_CANDIDATE_POOL_PINNED_NO_TEXT','candidate_count':len(pool),'new_page_log_rows':len(changes),'candidate_sha256':sha(HERE/'CANDIDATES.json'),'http_requests':calls,'network_bytes':received,'article_text_fetched':False,'model_reads':0,'fits':0,'quality_evaluations':0,'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu,'scope':'new-page log cohort, not proof of original prose or full research-history nonexposure'}
        write('POOL_LOCK.json',result);print(json.dumps(result))
    except Exception as error:
        write('STOP.json',{'error':repr(error),'http_requests':calls,'network_bytes':received,'wall_seconds':time.perf_counter()-start,'automatic_retry':False});raise
if __name__=='__main__':main()
