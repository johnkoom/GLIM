"""Stream HTML extraction and frozen Unicode probability reconstruction."""
import core as c
from html.parser import HTMLParser
from collections import Counter
import math,json,re
import numpy as np

c.verify();df=c.load(c.H/'DATA_FREEZE.json')
for name,value in df.items():assert c.sha(c.H/name)==value
class Stream(HTMLParser):
    def __init__(self):super().__init__(convert_charrefs=True);self.stack=[];self.parts=[];self.whole=[];self.dates=[];self.title='';self.icon=False;self.matches=0
    def flags(self):
        inside=any('view_cont' in cs for tag,cs in self.stack)
        skip=any(tag in {'figure','figcaption','img','script','style','iframe','video','audio','noscript','button'} or 'imageWrap' in cs for tag,cs in self.stack)
        return inside,skip
    def handle_starttag(self,tag,attrs):
        at=dict(attrs);cs=set(at.get('class','').split())
        if tag=='meta' and at.get('property')=='og:title':self.title=at.get('content','')
        if tag=='img' and at.get('src','').endswith('/open_type_01.png'):self.icon=True
        if 'view_cont' in cs:self.matches+=1
        if tag=='br':
            inside,skip=self.flags()
            if inside and not skip:self.parts.append('\n')
        if tag not in {'area','base','br','col','embed','hr','img','input','link','meta','param','source','track','wbr'}:self.stack.append((tag,cs))
    def handle_startendtag(self,tag,attrs):self.handle_starttag(tag,attrs);self.handle_endtag(tag)
    def handle_data(self,s):
        inside,skip=self.flags()
        if inside and not skip:self.parts.append(s)
        if not skip:self.whole.append(s)
        if any('variety' in cs for tag,cs in self.stack) and not skip:self.dates.append(s)
    def handle_endtag(self,tag):
        inside,skip=self.flags()
        if inside and not skip:
            if tag in {'p','div','li','h1','h2','h3','h4','h5','h6','blockquote','section','article','tr'}:self.parts.append('\n')
            elif tag in {'td','th'}:self.parts.append('\t')
        for i in range(len(self.stack)-1,-1,-1):
            if self.stack[i][0]==tag:self.stack=self.stack[:i];break
    def result(self):
        assert self.matches==1
        body='\n'.join(line.strip() for line in ''.join(self.parts).splitlines() if line.strip())
        date=re.search(r'\b(20\d\d\.\d\d\.\d\d)\b',''.join(self.dates));assert date is not None
        marker='텍스트에 한하여 공공누리 제1유형(출처표시)의 조건'
        lic=self.icon and marker in ''.join(self.whole)
        return {'body':body,'date':date.group(1),'title':self.title,'type1_text_marker':lic,'license_marker':marker if lic else None}

registry=c.load(c.H/'SOURCE_REGISTRY.json');http=c.load(c.H/'HTTP_RECORDS.json');candidates=c.load(c.H/'CANDIDATES.json')
ids=set()
for page in registry['lists']:
    # Independent href inventory, without the tree list selector.
    raw=(c.H/'html'/f'list_{page["page"]}.html').read_text(encoding='utf-8')
    found=set(map(int,re.findall(r'href=[\"\'](?:https://www\.korea\.kr)?/news/policyNewsView\.do\?newsId=(\d+)(?:&[^\"\']*)?[\"\']',raw)))
    assert sorted(found,reverse=True)==page['news_ids'];ids.update(found)
assert registry['candidate_news_ids']==sorted(ids-{148973095},reverse=True)[:30]
assert [r['news_id'] for r in candidates]==registry['candidate_news_ids']
for record in http:
    p=c.H/'html'/record['file']
    if p.exists():assert c.sha(p)==record['sha256'] and p.stat().st_size==record['bytes']
assert len(http)<=33 and sum(r['bytes'] for r in http)<=8*1024**2 and all(r['bytes']<=2*1024**2 for r in http)
for row in candidates:
    if row['error']:continue
    parser=Stream();parser.feed((c.H/'html'/f'{row["news_id"]}.html').read_text(encoding='utf-8'));a=parser.result()
    for key,value in a.items():assert row[key]==value,(row['news_id'],key)
def normalize(t):return ''.join(t.split())
def signatures(t):
    s=normalize(t);return s,{s[i:i+5] for i in range(max(0,len(s)-4))},{normalize(x) for x in t.splitlines() if len(normalize(x))>=80}
with np.load(c.ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    old=[''.join(chr(int(y)) for y in z['y'][z['doc']==d] if y!=c.EOS) for d in sorted(set(z['doc']))]
known=[signatures(t) for t in old];chosen=[];decisions=[]
for row in candidates:
    reasons=[];body=row.get('body','')
    if row['error']:reasons.append('FETCH_OR_PARSE_ERROR')
    else:
        if not '2026.09.01'<=row['date']<='2026.10.06':reasons.append('DATE')
        if not row['type1_text_marker']:reasons.append('TEXT_LICENSE_MARKER')
        if not 500<=len(body)<=8000:reasons.append('LENGTH')
        if not body or sum('가'<=v<='힣' for v in body)/len(body)<.3:reasons.append('HANGUL_RATIO')
    if not reasons:
        t,g,p=signatures(body)
        for tt,gg,pp in known:
            if t==tt or p&pp or len(g&gg)/len(g|gg)>=.35:reasons.append('DUPLICATE');break
        if not reasons:
            if len(chosen)<16:chosen.append(row);known.append((t,g,p))
            else:reasons.append('AFTER_FIRST_16')
    decisions.append({'news_id':row['news_id'],'selected':not reasons,'reasons':reasons,'body_chars':len(body)})
assert decisions==c.load(c.H/'SELECTION.json')
texts=c.load(c.H/'DOCUMENTS.json');assert texts=={str(r['news_id']):r['body'] for r in chosen}
assert len(texts)==16 and sum(len(v)+1 for v in texts.values())>=16000
for row in c.load(c.H/'DOCUMENT_MANIFEST.json'):
    assert c.sha(c.H/'html'/f'{row["news_id"]}.html')==row['html_sha256']
    assert c.hashlib.sha256(texts[str(row['news_id'])].encode('utf-8')).hexdigest()==row['body_sha256']

codec=c.load(c.P/'CODEC.json');inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def word(code):return ''.join(inverse[v] if t=='G' else chr(v) for t,v in code)
def han(y):return 0xac00<=y<=0xd7a3
def fields(y):
    a,x=divmod(y-0xac00,588);v,t=divmod(x,28);return a,v,t
def stat(hist):
    cc=Counter();cv=Counter();nh=0
    for y,n in hist.items():
        if han(y):a,v,t=fields(y);cc[a]+=n;cv[a,v]+=n;nh+=n
    return hist,sum(hist.values()),nh,dict(cc),dict(cv)
proj={}
for name,data in c.load(c.P/'BASE_PARENT.json').items():
    groups={}
    for k,hist,n in data:
        kk=word(k) if name=='u' else tuple(word(v) for v in k) if name=='RECENT' else tuple(k)
        counts=dict(hist);assert n==sum(counts.values());groups[kk]=stat(counts)
    proj[name]=groups
shared={key:stat(dict(hist)) for key,hist in c.load(c.P/'BASE_SHARED.json')}
support={word(k):n for k,n in c.load(c.P/'BASE_SUPPORT.json')};gate=c.load(c.P/'MODEL.json')['final_gate']
def active(s):return bool(s[2]) and han(s[1])
def ra(s):return len(s[3])>=2 and len(s[2])<=4 and all('가'<=v<='힣' for v in s[2])
def key(s,n):
    if n=='U':return ()
    if n=='c1':return (s[1],)
    if n=='c2':return s[:2]
    if n=='u':return s[2]
    return s[3][-1],s[2]
def advance(s,y):
    if y==c.EOS:return s[1],y,'',s[3]
    ch=chr(y)
    return (s[1],y,'',s[3][-1:]+(s[2],)) if ch.isspace() else (s[1],y,s[2]+ch,s[3])
def prior(s,y):
    a,v,t=fields(y) if han(y) else (0,0,0);q=1/(c.EOS-2048+1);h=11172*q;cc=588*q;cv=28*q
    for n,tau in [('U',1),('c1',16),('c2',16),('u',32),('RECENT',32)]:
        if n in {'u','RECENT'} and not ra(s):continue
        hist,N,H,C,CV=proj[n].get(key(s,n),({},0,0,{},{}))
        q=(hist.get(y,0)+tau*q)/(N+tau);h=(H+tau*h)/(N+tau)
        cc=(C.get(a,0)+tau*cc)/(N+tau);cv=(CV.get((a,v),0)+tau*cv)/(N+tau)
    return q,h,cc,cv
def predict(s,y):
    r,h,cc,cv=prior(s,y);p=r;n=0
    if active(s):
        n=support.get(s[2],0)
        if han(y):
            tab=shared.get(codec['jong_values'][(s[1]-0xac00)%28])
            if tab:
                hist,N,H,C,CV=tab;a,v,t=fields(y);nc=C.get(a,0);ncv=CV.get((a,v),0)
                p=h*((nc+64*cc/h)/(N+64))*((ncv+64*cv/cc)/(nc+64))*((hist.get(y,0)+64*r/cv)/(ncv+64))
    b=0 if n==0 else 1 if n<4 else 2 if n<16 else 3;g=gate['support'][b];glob=gate['global']
    q=[r]*4 if r==p else [r,(r+p)/2,(1-glob)*r+glob*p,(1-g)*r+g*p]
    return r,p,n,q
rows=[];prob=[];dense_states=[]
for d in sorted(map(int,texts)):
    s=(c.START,c.START,'',());ys=[*(ord(v) for v in texts[str(d)]),c.EOS]
    assert ys.count(c.EOS)==1
    for pos,y in enumerate(ys):
        if active(s) and len(dense_states)<3:dense_states.append(s)
        r,p,n,q=predict(s,y);rows.append([d,pos,r,p,n]);prob.append(q);s=advance(s,y)
rows=np.asarray(rows);prob=np.asarray(prob)
with np.load(c.H/'PREDICTIONS.npz') as z:stored_rows=z['rows'].copy();stored_prob=z['probability'].copy()
assert np.array_equal(rows[:,[0,1,4]],stored_rows[:,[0,1,4]])
error=float(np.max(np.abs(np.log2(rows[:,2:4])-np.log2(stored_rows[:,2:4]))));assert error<1e-10
qerror=float(np.max(np.abs(np.log2(prob)-np.log2(stored_prob))));assert qerror<1e-10
bits=-np.log2(prob);tot=bits.sum(axis=0);ds=sorted(map(int,texts));db=np.asarray([bits[rows[:,0]==d].sum(axis=0) for d in ds])
rng=np.random.default_rng(11602);boot=db[rng.integers(0,len(ds),size=(2000,len(ds)))].sum(axis=1)
ci=np.quantile(boot[:,:3].min(axis=1)-boot[:,3],[.025,.975]);gain=(tot[:3]-tot[3])/len(rows)
passed=bool(np.all(gain>=.002) and ci[0]>0);result=c.load(c.H/'RESULT.json')
assert np.allclose(tot,result['bits'],rtol=0,atol=1e-7) and np.allclose(tot/len(rows),result['bpc'],rtol=0,atol=1e-10)
assert np.allclose(ci,result['strongest_doc_ci'],rtol=0,atol=1e-7) and result['quality_gate']==passed
assert np.allclose(gain,result['support_vs_reference_bpc'],rtol=0,atol=1e-10)
assert result['status']==('FROZEN_POLICY_DOCUMENT_TRANSFER_PASS' if passed else 'NO_GAIN_IN_FROZEN_POLICY_DOCUMENT_SCOPE')
assert result['fit_calls']==0 and result['documents']==16 and result['source_chars']==len(rows)-16 and result['eos']==16
for i,d in enumerate(ds):assert np.allclose(db[i],result['doc_bits'][str(d)],rtol=0,atol=1e-7)
bins=np.array([0 if n==0 else 1 if n<4 else 2 if n<16 else 3 for n in rows[:,4]])
for i in range(4):
    g=result['support_bins'][str(i)];assert g['symbols']==int(sum(bins==i))
    assert np.allclose(bits[bins==i].sum(axis=0),g['bits'],rtol=0,atol=1e-7)
masserror=0.
for s in dense_states:
    dense=np.asarray([predict(s,y)[3] for y in range(0xac00,0xd7a4)]);assert np.all(dense>0)
    err=float(np.max(np.abs(dense.sum(axis=0)-prior(s,0xac00)[1])));masserror=max(masserror,err);assert err<1e-10
    for y in [32,c.EOS]:assert predict(s,y)[3]==[prior(s,y)[0]]*4
c.verify()
for name,value in df.items():assert c.sha(c.H/name)==value
before=c.load(c.H/'BEFORE_SCORE.json');assert before['training_calls']==0 and before['ready_before_score'] is True and before['data_hashes']==df
for path,value in before['checkpoint_hashes'].items():assert c.sha(path)==value
assert before['gate']==gate
c.save('AUDIT.json',{'status':'PASS_FROZEN_PUBLIC_DOCUMENT_SCOPE','source_documents':16,'symbols':len(rows),
                     'stream_extraction_and_registered_selection_match':True,'max_base_log_error':error,'max_mixed_log_error':qerror,
                     'dense_histories':len(dense_states),'dense_queries':len(dense_states)*11172,'max_han_mass_error':masserror,
                     'no_fit_or_state_count_write':True,'models_inputs_and_data_unchanged':True,
                     'author_scope':'Separate stream/Unicode implementation by primary author; redteam read-only review distinct.'})
print(json.dumps({'audit':'PASS','base_log_error':error,'mixed_log_error':qerror,'mass_error':masserror}))
