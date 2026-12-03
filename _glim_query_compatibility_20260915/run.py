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
    maps=[]
    def cells(v):
        return [('SUPPORT',v[:3]),('AGREEMENT',v[:4]),('QUERY_MATCH',v[:3]+(v[4],)),('WRONG_QUERY',v[:3]+(v[5],))]
    def feature_fn(full,a,b):
        cache={};bands=defaultdict(list);wrong={}
        for c,n in full.n1.items():
            if 0xac00<=c<=0xd7a3:bands[n.bit_length()-1].append(c)
        for cs in bands.values():
            cs.sort(key=lambda c:hashlib.sha256(('wrong-query-98103|'+str(c)).encode()).hexdigest())
            for i,c in enumerate(cs):wrong[c]=cs[(i+1)%len(cs)]
        maps.append({str(c):v for c,v in sorted(wrong.items())})
        def overlap(x,y):
            nx=sum(x.values());ny=sum(y.values())
            if min(nx,ny)<4:return None
            mass=sum(min(x[c]*ny,y[c]*nx) for c in x.keys()&y.keys())
            den=nx*ny
            assert 0<=mass<=den
            return mass,den
        def category(*pairs):
            if any(p is None for p in pairs):return 0
            if any(4*p[0]<p[1] for p in pairs):return 1
            if any(2*p[0]<p[1] for p in pairs):return 2
            return 3
        def anchor(m,h,c):
            return m.c1.get(c,Counter())-m.c2.get(h,Counter()) if c==h[1] else m.c1.get(c,Counter())
        def features(h):
            if h not in cache:
                fs=[];own=full.n2.get(h,0);w=wrong.get(h[1],h[1])
                qa=anchor(a,h,h[1]);qb=anchor(b,h,h[1]);wa=anchor(a,h,w);wb=anchor(b,h,w)
                for d in range(6):
                    g=core.groupkey(h,d)
                    da=a.g[d].get(g,Counter())-a.c2.get(h,Counter());db=b.g[d].get(g,Counter())-b.c2.get(h,Counter())
                    na=sum(da.values());nb=sum(db.values())
                    assert na+nb==full.ng[d].get(g,0)-own
                    agreement=category(overlap(da,db))
                    query=category(overlap(qa,db),overlap(qb,da))
                    bad=category(overlap(wa,db),overlap(wb,da))
                    fs.append((d,bins(own,(3,15)),bins(na+nb,(7,31)),agreement,query,bad))
                cache[h]=fs
            return cache[h]
        return features
    risk=[{mode:defaultdict(lambda:defaultdict(lambda:[0,0.0])) for mode in ['SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']} for _ in range(3)]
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
                    for mode,c in cells(v):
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
          'document_order':ids,'wrong_query_maps':maps,'state_hashes':{n:sha(HERE/n) for n in ['FINAL_FULL.json','FINAL_A.json','FINAL_B.json']},'test_parsed':False}
    dump('MODEL_LOCK.json',lock)
    test=rows('TEST.jsonl')
    def select(fs,mode):
        selected=0;score=0.0
        for v in fs:
            c=dict(cells(v))[mode]
            s=tables[mode].get(key(c),{}).get('score',0.0)
            if s>score+1e-12:score=s;selected=v[0]+1
        return selected
    names=['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY'];docscore=defaultdict(lambda:{n:{'raw':0.0,'eos':0.0} for n in names})
    outputs=[];hits=Counter();byseen=defaultdict(lambda:{'events':0,**{n:0.0 for n in names}});raw=0
    for doc,h,y in core.events(test):
        ps=full.probs(h,y)[bi];fs=features(h) if core.hh(h) else []
        picks={'BASE':0,'GLOBAL':global_choice,'EXACT':exact_choice.get(key(h),0),'SUPPORT':select(fs,'SUPPORT'),'AGREEMENT':select(fs,'AGREEMENT'),'QUERY_MATCH':select(fs,'QUERY_MATCH'),'WRONG_QUERY':select(fs,'WRONG_QUERY')}
        qs={n:ps[j] for n,j in picks.items()};kind='eos' if y==0x110000 else 'raw'
        for n,q in qs.items():docscore[doc][n][kind]-=math.log2(q)
        if kind=='raw':
            raw+=1;tag='seen' if h in full.c2 else 'unseen';byseen[tag]['events']+=1
            for n,q in qs.items():byseen[tag][n]-=math.log2(q)
        for n,j in picks.items():
            if j and core.hh(h):hits[n]+=1
        outputs.append({'doc':doc,'h':h,'y':y,'features':fs,'choices':picks,'probabilities':qs})
    bpc={n:math.fsum(v[n]['raw'] for v in docscore.values())/raw for n in names};gain={n:bpc[n]-bpc['QUERY_MATCH'] for n in names if n!='QUERY_MATCH'}
    status='LIMITED_SIGNAL_COMPONENT' if gain['BASE']>=.01 and gain['AGREEMENT']>=.005 and gain['WRONG_QUERY']>=.005 else 'NO_GAIN_IN_SCOPE'
    result={'status':status,'raw_bpc':bpc,'eos_bits':{n:math.fsum(v[n]['eos'] for v in docscore.values()) for n in names},
       'gains_query_match':gain,'beta':core.BETAS[bi],'global_choice':global_choice,'exact_rules':len(exact_choice),
       'positive_cells':{n:sum(c['score']>0 for c in table.values()) for n,table in tables.items()},
       'all_cells':{n:len(table) for n,table in tables.items()},'raw_characters':raw,'events':len(outputs),
       'applied_hh_events':dict(hits),'seen_unseen':dict(byseen),'test_documents':len(docscore),'stage2_percent':83}
    dump('TEST_PROBABILITIES.json',outputs);dump('DOCUMENT_SCORES.json',docscore);dump('RESULT.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
