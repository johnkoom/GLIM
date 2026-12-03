"""Score-blind snapshot of the first eligible public documents."""
import core as c
import json,time
from threading import Lock
from urllib.request import Request,build_opener,HTTPRedirectHandler
from concurrent.futures import ThreadPoolExecutor

c.verify();start=time.perf_counter();requests=[];budget_lock=Lock();downloaded_bytes=0;reserved_bytes=0
class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):return None
def fetch(url,name):
    global downloaded_bytes,reserved_bytes
    t=time.perf_counter();data=b'';p=c.H/'html'/name
    try:
        with build_opener(NoRedirect()).open(Request(url,headers={'User-Agent':'GLIMResearch/1.0 (bounded public text validation)','Accept-Encoding':'identity'}),timeout=8) as f:
            while True:
                with budget_lock:
                    remaining=8*1024**2-downloaded_bytes-reserved_bytes
                    assert remaining>0,'Total response entity byte cap'
                    allowance=min(65536,remaining,2*1024**2+1-len(data));assert allowance>0,'Response cap'
                    reserved_bytes+=allowance
                block=b''
                try:block=f.read(allowance)
                finally:
                    with budget_lock:reserved_bytes-=allowance;downloaded_bytes+=len(block)
                data+=block
                if len(block)<allowance:break
            p.write_bytes(data)
            assert len(data)<=2*1024**2,'Response cap'
            assert f.headers.get('Content-Encoding','identity')=='identity','Encoded response unsupported'
            assert f.geturl().startswith('https://www.korea.kr/'),'Redirect origin'
        record={'url':url,'file':name,'bytes':len(data),'sha256':c.sha(p),'seconds':time.perf_counter()-t,'error':None}
        return data.decode('utf-8'),record
    except Exception as e:
        if data and not p.exists():p.write_bytes(data)
        return None,{'url':url,'file':name,'bytes':len(data),'sha256':c.sha(p) if p.exists() else None,'seconds':time.perf_counter()-t,'error':type(e).__name__+': '+str(e)}
ids=set();lists=[]
for page in range(1,4):
    url=f'https://www.korea.kr/news/policyNewsList.do?pageIndex={page}';raw,record=fetch(url,f'list_{page}.html');requests.append(record)
    assert raw is not None,record
    found=sorted(c.list_ids(raw),reverse=True);ids.update(found);lists.append({'page':page,'news_ids':found})
ids=sorted(ids-{148973095},reverse=True)[:30]
c.save('SOURCE_REGISTRY.json',{'lists':lists,'candidate_news_ids':ids,'source_inspection_excluded_ids':[148973095],
                             'source':'https://www.korea.kr/news/policyNewsList.do','selection':'Numeric news ID descending; no predictions consulted.'})
def article(news_id):
    url=f'https://www.korea.kr/news/policyNewsView.do?newsId={news_id}';raw,record=fetch(url,f'{news_id}.html')
    row={'news_id':news_id,'url':url,'error':record['error']}
    if raw is not None:
        try:row.update(c.parse_article(raw))
        except Exception as e:row['error']=type(e).__name__+': '+str(e)
    return row,record
with ThreadPoolExecutor(max_workers=3) as pool:downloaded=list(pool.map(article,ids))
candidates=[r for r,record in downloaded];requests.extend(record for r,record in downloaded)
c.save('HTTP_RECORDS.json',requests);c.save('CANDIDATES.json',candidates)
assert len(requests)<=33 and sum(r['bytes'] for r in requests)<=8*1024**2 and all(r['bytes']<=2*1024**2 for r in requests)
old=c.old_documents();chosen,decisions=c.select_documents(candidates,old);c.save('SELECTION.json',decisions)
documents={str(row['news_id']):row['body'] for row in chosen};symbols=sum(len(t)+1 for t in documents.values())
c.save('INPUT_GATE.json',{'documents':len(chosen),'symbols':symbols,'minimum_documents':16,'minimum_symbols':16000,
                         'passed':len(chosen)==16 and symbols>=16000,'old_exposed_documents':len(old),'seconds':time.perf_counter()-start})
assert len(chosen)==16 and symbols>=16000,'INPUT_INVALID; do not fill or repair this sample.'
c.save('DOCUMENTS.json',documents)
c.save('DOCUMENT_MANIFEST.json',[{k:row[k] for k in ['news_id','url','title','date','type1_text_marker','license_marker']}|{'html_sha256':c.sha(c.H/'html'/f'{row["news_id"]}.html'),'body_sha256':c.hashlib.sha256(row['body'].encode('utf-8')).hexdigest(),'body_chars':len(row['body'])} for row in chosen])
c.save('DATA_FREEZE.json',{n:c.sha(c.H/n) for n in ['SOURCE_REGISTRY.json','HTTP_RECORDS.json','CANDIDATES.json','SELECTION.json','INPUT_GATE.json','DOCUMENTS.json','DOCUMENT_MANIFEST.json']})
c.verify();print(json.dumps({'input_gate':'PASS','documents':len(chosen),'symbols':symbols,'http_responses':len(requests),'bytes':sum(r['bytes'] for r in requests)}))
