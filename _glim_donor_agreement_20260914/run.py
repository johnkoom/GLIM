import hashlib,importlib.util,json,math
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_sharing_exception_20260913'
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def rows(n):return [json.loads(x) for x in (HERE/n).read_text(encoding='utf8').splitlines()]
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def key(x):return ','.join(map(str,x))
def choose(row):
    k=0
    for j in range(1,len(row)):
        if row[j]<row[k]-1e-9:k=j
    return k
def bins(n,hi):return 0 if n==0 else 1 if n<=hi[0] else 2 if n<=hi[1] else 3
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=load('MANIFEST.json')
    assert sha(HERE/'FIT.jsonl')==manifest['fit_sha256'] and sha(HERE/'TEST.jsonl')==manifest['test_sha256']
    dump('EXECUTION_START.json',{'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},
      'fit_sha256':sha(HERE/'FIT.jsonl'),'test_sha256':sha(HERE/'TEST.jsonl'),'manifest_sha256':sha(HERE/'MANIFEST.json')})
    spec=importlib.util.spec_from_file_location('fixed_probabilities',OLD/'run.py');core=importlib.util.module_from_spec(spec);spec.loader.exec_module(core)
    fit=rows('FIT.jsonl')
    ids=sorted({r['document_id'] for r in fit},key=lambda d:hashlib.sha256(('donor-fit-98002|'+d).encode()).hexdigest())
    rank={d:i for i,d in enumerate(ids)}
    def models(rs,prefix,source_rule):
        full=core.Model(rs);a=core.Model([r for r in rs if source_rule(rank[r['document_id']])==0]);b=core.Model([r for r in rs if source_rule(rank[r['document_id']])==1])
        for label,m in [('FULL',full),('A',a),('B',b)]:dump(f'{prefix}_{label}.json',m.export())
        return full,a,b
    def feature_fn(full,a,b):
        cache={}
        def features(h):
            if h not in cache:
                fs=[];own=full.n2.get(h,0)
                for d in range(6):
                    g=core.groupkey(h,d)
                    na=a.ng[d].get(g,0)-a.n2.get(h,0);nb=b.ng[d].get(g,0)-b.n2.get(h,0)
                    assert na+nb==full.ng[d].get(g,0)-own
                    agreement=0
                    if min(na,nb)>=4:
                        ra=a.g[d].get(g,{});rb=b.g[d].get(g,{});oa=a.c2.get(h,{});ob=b.c2.get(h,{})
                        mass=sum(min((ra[y]-oa.get(y,0))*nb,(rb[y]-ob.get(y,0))*na) for y in ra.keys()&rb.keys())
                        denominator=na*nb
                        assert 0<=mass<=denominator
                        agreement=1 if 4*mass<denominator else 2 if 2*mass<denominator else 3
                    fs.append((d,bins(own,(3,15)),bins(na+nb,(7,31)),agreement))
                cache[h]=fs
            return cache[h]
        return features
    risk=[{'SUPPORT':defaultdict(lambda:defaultdict(lambda:[0,0.0])),
           'AGREEMENT':defaultdict(lambda:defaultdict(lambda:[0,0.0]))} for _ in range(3)]
    totals=[[0.0]*7 for _ in range(3)];exact=[defaultdict(lambda:[0.0]*6) for _ in range(3)];hd=defaultdict(set);hn=Counter()
    for f in [0,1]:
        train=[r for r in fit if rank[r['document_id']]%2!=f];val=[r for r in fit if rank[r['document_id']]%2==f]
        full,a,b=models(train,f'OOF{f}',lambda i:(i//2)%2);features=feature_fn(full,a,b)
        for doc,h,y in core.events(val):
            losses=[[-math.log2(q) for q in row] for row in full.probs(h,y)]
            for bi,row in enumerate(losses):
                for j,v in enumerate(row):totals[bi][j]+=v
            if not core.hh(h):continue
            fs=features(h);hd[h].add(doc);hn[h]+=1
            for bi,row in enumerate(losses):
                for d,v in enumerate(fs):
                    saved=row[0]-row[d+1];exact[bi][h][d]+=saved
                    for mode,c in [('SUPPORT',v[:3]),('AGREEMENT',v)]:
                        cell=risk[bi][mode][c][doc];cell[0]+=1;cell[1]+=saved
        del full,a,b,features
    bi=choose([row[0] for row in totals]);global_choice=choose(totals[bi])
    def collapse(table):
        result={}
        for cell,ds in table.items():
            n=sum(v[0] for v in ds.values());saved=math.fsum(v[1] for v in ds.values());positive=sum(v[1]>1e-9 for v in ds.values());nd=len(ds)
            score=saved/(n+64) if n>=32 and nd>=4 and positive*3>=2*nd and saved>0 else 0.0
            result[key(cell)]={'score':score,'events':n,'documents':nd,'positive_documents':positive,'saved_bits':saved}
        return result
    tables={mode:collapse(table) for mode,table in risk[bi].items()}
    exact_choice={}
    for h,savings in exact[bi].items():
        best=choose([-v for v in savings])
        if hn[h]>=4 and len(hd[h])>=2 and savings[best]>2:exact_choice[key(h)]=best+1
    dump('OOF.json',{'all_losses':totals,'selected_beta':core.BETAS[bi],
      'risk_by_document':{mode:{key(c):dict(ds) for c,ds in table.items()} for mode,table in risk[bi].items()},
      'exact_saved':{key(h):v for h,v in exact[bi].items()},'exact_events':{key(h):n for h,n in hn.items()},
      'exact_documents':{key(h):sorted(v) for h,v in hd.items()}})
    full,a,b=models(fit,'FINAL',lambda i:i%2);features=feature_fn(full,a,b)
    lock={'beta':core.BETAS[bi],'global_choice':global_choice,'tables':tables,'exact_choice':exact_choice,
          'document_order':ids,'state_hashes':{n:sha(HERE/n) for n in ['FINAL_FULL.json','FINAL_A.json','FINAL_B.json']},'test_parsed':False}
    dump('MODEL_LOCK.json',lock)
    test=rows('TEST.jsonl')
    def select(fs,mode):
        selected=0;score=0.0
        for v in fs:
            c=v[:3] if mode=='SUPPORT' else v
            s=tables[mode].get(key(c),{}).get('score',0.0)
            if s>score+1e-12:score=s;selected=v[0]+1
        return selected
    names=['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT'];docscore=defaultdict(lambda:{n:{'raw':0.0,'eos':0.0} for n in names})
    outputs=[];hits=Counter();byseen=defaultdict(lambda:{'events':0,**{n:0.0 for n in names}});raw=0
    for doc,h,y in core.events(test):
        ps=full.probs(h,y)[bi];fs=features(h) if core.hh(h) else []
        picks={'BASE':0,'GLOBAL':global_choice,'EXACT':exact_choice.get(key(h),0),'SUPPORT':select(fs,'SUPPORT'),'AGREEMENT':select(fs,'AGREEMENT')}
        qs={n:ps[j] for n,j in picks.items()};kind='eos' if y==0x110000 else 'raw'
        for n,q in qs.items():docscore[doc][n][kind]-=math.log2(q)
        if kind=='raw':
            raw+=1;tag='seen' if h in full.c2 else 'unseen';byseen[tag]['events']+=1
            for n,q in qs.items():byseen[tag][n]-=math.log2(q)
        for n,j in picks.items():
            if j and core.hh(h):hits[n]+=1
        outputs.append({'doc':doc,'h':h,'y':y,'features':fs,'choices':picks,'probabilities':qs})
    bpc={n:math.fsum(v[n]['raw'] for v in docscore.values())/raw for n in names};gain={n:bpc[n]-bpc['AGREEMENT'] for n in names if n!='AGREEMENT'}
    status='LIMITED_SIGNAL_COMPONENT' if gain['BASE']>=.01 and gain['SUPPORT']>=.005 else 'NO_GAIN_IN_SCOPE'
    result={'status':status,'raw_bpc':bpc,'eos_bits':{n:math.fsum(v[n]['eos'] for v in docscore.values()) for n in names},
       'gains_agreement':gain,'beta':core.BETAS[bi],'global_choice':global_choice,'exact_rules':len(exact_choice),
       'positive_cells':{n:sum(c['score']>0 for c in table.values()) for n,table in tables.items()},
       'all_cells':{n:len(table) for n,table in tables.items()},'raw_characters':raw,'events':len(outputs),
       'applied_hh_events':dict(hits),'seen_unseen':dict(byseen),'test_documents':len(docscore),'stage2_percent':83}
    dump('TEST_PROBABILITIES.json',outputs);dump('DOCUMENT_SCORES.json',docscore);dump('RESULT.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
