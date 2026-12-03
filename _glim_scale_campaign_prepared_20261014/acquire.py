"""Pinned static snapshot, preregistered row indices, no live Wikipedia API."""
import hashlib,json,random,urllib.request,urllib.parse
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    cp=HERE/'CONTRACT.json';c=json.loads(cp.read_text(encoding='utf-8'))
    a=json.loads((HERE/'AUTHORIZATION.json').read_text(encoding='utf-8'))
    if a.get('approved') is not True or a.get('new_public_corpus') is not True or a.get('contract_sha256')!=sha(cp):raise RuntimeError('AUTHORITY_RECORD')
    if any(sha(HERE/n)!=h for n,h in c['sources'].items()):raise ValueError('SOURCE_HASH')
    out=HERE/'output';out.mkdir(exist_ok=True)
    if json.loads((out/'START.json').read_text(encoding='utf-8'))['contract_sha256']!=sha(cp):raise RuntimeError('SUPERVISOR_REQUIRED')
    with (out/'ACQUIRE_START.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(cp)},f)
    order=list(c['candidate_row_indices']);random.Random(c['selection_seed']).shuffle(order)
    with (out/'CANDIDATE_LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(cp),'dataset':c['source'],'repo_sha':c['dataset_repo_sha'],'row_indices_in_selection_order':order},f)
    received=0;requests=0
    def get(url):
        nonlocal received,requests
        requests+=1
        if requests>c['max_HTTP_requests']:raise RuntimeError('REQUEST_CAP')
        req=urllib.request.Request(url,headers={'User-Agent':'GLIM-static-confirmation/1.0'})
        with urllib.request.urlopen(req,timeout=30) as r:raw=r.read(4*1024*1024+1)
        received+=len(raw)
        if len(raw)>4*1024*1024 or received>c['max_network_bytes']:raise RuntimeError('NETWORK_CAP')
        return json.loads(raw),hashlib.sha256(raw).hexdigest()
    info,_=get('https://huggingface.co/api/datasets/wikimedia/wikipedia')
    if info['sha']!=c['dataset_repo_sha']:raise ValueError('SNAPSHOT_REVISION_CHANGED')
    rows={};batches=[]
    for offset in range(1000,4000,100):
        query=urllib.parse.urlencode({'dataset':'wikimedia/wikipedia','config':'20231101.ko','split':'train','offset':offset,'length':100})
        batch,h=get('https://datasets-server.huggingface.co/rows?'+query)
        for item in batch['rows']:
            if item.get('truncated_cells'):continue
            rows[item['row_idx']]=item['row']
        batches.append({'offset':offset,'response_sha256':h})
    info,_=get('https://huggingface.co/api/datasets/wikimedia/wikipedia')
    if info['sha']!=c['dataset_repo_sha']:raise ValueError('SNAPSHOT_REVISION_CHANGED')
    import numpy as np
    known=Path(c['known_corpus']['path'])
    if sha(known)!=c['known_corpus']['sha256']:raise ValueError('KNOWN_HASH')
    with np.load(known,allow_pickle=False) as z:old=[''.join(chr(int(y)) for y in z['y'][z['doc']==d] if int(y)<0x110000) for d in np.unique(z['doc'])]
    def shingles(t):return {t[i:i+80] for i in range(0,max(0,len(t)-79),20)}
    previous=Path(c['previous_confirmation']['path'])
    if sha(previous)!=c['previous_confirmation']['sha256']:raise ValueError('PREVIOUS_CONFIRMATION_HASH')
    old += [json.loads(line)['text'] for line in previous.read_text(encoding='utf-8').splitlines()]
    prior=set().union(*(shingles(t) for t in old));seen=set();sets=[];accepted=[];rejected=[]
    for index in order:
        if index not in rows:rejected.append({'row':index,'reason':'MISSING_OR_TRUNCATED'});continue
        row=rows[index];text=row['text'];h=hashlib.sha256(text.encode('utf-8')).hexdigest();s=shingles(text);reason=None
        if not 300<=len(text)<=4000:reason='LENGTH'
        elif not any('\uac00'<=ch<='\ud7a3' for ch in text):reason='NO_HANGUL'
        elif h in seen or text in old:reason='DUPLICATE'
        elif s and len(s&prior)/len(s)>=.20:reason='KNOWN_OVERLAP'
        elif any(s and len(s&t)/max(1,len(s|t))>=.20 for t in sets):reason='BATCH_OVERLAP'
        if reason:rejected.append({'row':index,'reason':reason});continue
        accepted.append({'pageid':int(row['id']),'title':row['title'],'url':row['url'],'text':text,'sha256':h,'snapshot_row':index})
        seen.add(h);sets.append(s)
        if len(accepted)==c['documents']:break
    if len(accepted)!=c['documents']:
        with (out/'INPUT_FAILURE.json').open('x',encoding='utf-8') as f:json.dump({'accepted':len(accepted),'rejected':rejected},f)
        raise RuntimeError('INPUT_INVALID_NO_SCORING')
    for index,d in enumerate(accepted):
        d['partition']='TRAIN' if index<128 else 'DEV' if index<152 else 'CONF'
    with (out/'documents.jsonl').open('x',encoding='utf-8') as f:
        for d in accepted:f.write(json.dumps(d,ensure_ascii=False)+'\n')
    with (out/'INPUT_LOCK.json').open('x',encoding='utf-8') as f:json.dump({'contract_sha256':sha(cp),'jsonl_sha256':sha(out/'documents.jsonl'),'documents':len(accepted),'requests':requests,'received_bytes':received,'dataset_repo_sha':c['dataset_repo_sha'],'candidate_lock_sha256':sha(out/'CANDIDATE_LOCK.json'),'batches':batches,'rejected':rejected,'license':['cc-by-sa-3.0','gfdl'],'dedup_scope':'registered frozen-training corpus and within batch only','sample_scope':'preregistered rows1000..3999, not representative random Korean population'},f,ensure_ascii=False,indent=2)
if __name__=='__main__':main()
