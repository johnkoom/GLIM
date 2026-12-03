import hashlib,importlib.util,json,math,struct
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OLD=ROOT/'_glim_sharing_exception_20260913'
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def records(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines()]
def key(x):return ','.join(str(v) for v in x)
def best(row):
    win=0
    for j in range(1,len(row)):
        if row[j]<row[win]-1e-9:win=j
    return win
def bucket(n,limits):return sum(n>c for c in limits)
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    manifest=load('MANIFEST.json');execstart=load('EXECUTION_START.json')
    for p,h in manifest['prior_input_hashes'].items():assert sha(Path(p))==h
    for p,h in manifest['protected'].items():assert sha(Path(p))==h
    for p,h in execstart['code_hashes'].items():assert sha(HERE/p)==h
    assert sha(HERE/'CONTRACT.md')==manifest['contract_sha256']
    assert sha(HERE/'FIT.jsonl')==manifest['fit_sha256'];assert sha(HERE/'TEST.jsonl')==manifest['test_sha256']
    oldids=set();oldtext=set()
    for p in manifest['prior_input_hashes']:
        for r in records(Path(p)):
            oldids.add(r['document_id'])
            if r['text'].strip():oldtext.add(r['text'])
    fit=records(HERE/'FIT.jsonl');test=records(HERE/'TEST.jsonl')
    assert not {r['document_id'] for r in test}&oldids
    assert not {r['text'] for r in test if r['text'].strip()}&oldtext
    source_hashes={d['id']:d['content_sha256'] for d in manifest['test_documents']}
    td=defaultdict(list)
    for r in test:td[r['document_id']].append(r)
    for d,rs in td.items():
        digest=hashlib.sha256()
        for r in rs:
            b=r['text'].encode('utf8');digest.update(struct.pack('<Q',len(b)));digest.update(b)
        assert digest.hexdigest()==source_hashes[d]
        assert int(hashlib.sha256(('query-compatibility-98101:'+digest.hexdigest()).encode()).hexdigest(),16)%5==0
    spec=importlib.util.spec_from_file_location('unicode_reference',OLD/'audit.py');refmod=importlib.util.module_from_spec(spec);spec.loader.exec_module(refmod)
    refmod.HERE=HERE
    ids=sorted({r['document_id'] for r in fit},key=lambda d:hashlib.sha256(('donor-fit-98002|'+d).encode()).hexdigest())
    rank={d:i for i,d in enumerate(ids)};lock=load('MODEL_LOCK.json');bi=[4,16,64].index(lock['beta'])
    assert ids==lock['document_order']
    def build(rs,prefix,divide):
        return (refmod.Reference(rs,prefix+'_FULL.json'),
           refmod.Reference([r for r in rs if divide(rank[r['document_id']])==0],prefix+'_A.json'),
           refmod.Reference([r for r in rs if divide(rank[r['document_id']])==1],prefix+'_B.json'))
    maps=[]
    def cells(v):
        return [('SUPPORT',v[:3]),('AGREEMENT',v[:4]),('QUERY_MATCH',v[:3]+(v[4],)),('WRONG_QUERY',v[:3]+(v[5],))]
    def make_features(full,a,b):
        cached={};strata=defaultdict(list);mapping={}
        for c,counts in full.one.items():
            if 0xac00<=c<=0xd7a3:strata[int(math.log2(sum(counts.values())))].append(c)
        for members in strata.values():
            ordered=sorted(members,key=lambda c:hashlib.sha256(f'wrong-query-98103|{c}'.encode()).digest())
            mapping.update(zip(ordered,ordered[1:]+ordered[:1]))
        maps.append({str(c):mapping[c] for c in sorted(mapping)})
        def dist(ref,c,h):
            r=Counter(ref.one.get(c,{}))
            if c==h[1]:r.subtract(ref.two.get(h,{}))
            assert all(v>=0 for v in r.values())
            return +r
        def similarity(x,y):
            nx,ny=sum(x.values()),sum(y.values())
            if nx<4 or ny<4:return None
            return sum((min(Fraction(x[c],nx),Fraction(y[c],ny)) for c in x if c in y),Fraction())
        def quantize(*sims):
            if None in sims:return 0
            value=min(sims)
            return 1 if value<Fraction(1,4) else 2 if value<Fraction(1,2) else 3
        def get(h):
            if h in cached:return cached[h]
            values=[];w=mapping.get(h[1],h[1]);qa=dist(a,h[1],h);qb=dist(b,h[1],h);wa=dist(a,w,h);wb=dist(b,w,h)
            for d,address in enumerate(refmod.addresses(h)):
                da=Counter(a.groups[d].get(address,{}));da.subtract(a.two.get(h,{}));da=+da
                db=Counter(b.groups[d].get(address,{}));db.subtract(b.two.get(h,{}));db=+db
                na,nb=sum(da.values()),sum(db.values())
                assert na+nb==full.ng[d].get(address,0)-full.n2.get(h,0)
                agree=quantize(similarity(da,db));query=quantize(similarity(qa,db),similarity(qb,da));bad=quantize(similarity(wa,db),similarity(wb,da))
                values.append((d,bucket(full.n2.get(h,0),(0,3,15)),bucket(na+nb,(0,7,31)),agree,query,bad))
            cached[h]=values;return values
        return get
    totals=[[0.0]*7 for _ in range(3)];risk={mode:defaultdict(lambda:defaultdict(lambda:[0,0.0])) for mode in ['SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']}
    exact=defaultdict(lambda:[0.0]*6);hd=defaultdict(set);hn=Counter();oof_events=0
    for f in [0,1]:
        rs=[r for r in fit if rank[r['document_id']]%2!=f]
        full,a,b=build(rs,f'OOF{f}',lambda i:i//2%2);feature=make_features(full,a,b)
        for doc,h,y in refmod.sequence([r for r in fit if rank[r['document_id']]%2==f]):
            loss=[[-math.log2(q) for q in ps] for ps in full.probabilities(h,y)];oof_events+=1
            for i,ls in enumerate(loss):
                for j,v in enumerate(ls):totals[i][j]+=v
            if not refmod.ishh(h):continue
            hd[h].add(doc);hn[h]+=1
            for d,v in enumerate(feature(h)):
                saved=loss[bi][0]-loss[bi][d+1];exact[h][d]+=saved
                for mode,cell in cells(v):
                    risk[mode][cell][doc][0]+=1;risk[mode][cell][doc][1]+=saved
        del full,a,b,feature
    oof=load('OOF.json');maxloss=max(abs(totals[i][j]-oof['all_losses'][i][j]) for i in range(3) for j in range(7))
    assert best([v[0] for v in totals])==bi and maxloss<1e-7
    assert best(totals[bi])==lock['global_choice']
    tables={};maxcredit=0.0;credit_checks=0
    for mode,table in risk.items():
        tables[mode]={}
        assert {key(c) for c in table}==set(oof['risk_by_document'][mode])
        for cell,ds in table.items():
            cs=key(cell);original=oof['risk_by_document'][mode][cs]
            assert set(ds)==set(original)
            for doc,(n,s) in ds.items():
                assert n==original[doc][0];maxcredit=max(maxcredit,abs(s-original[doc][1]));credit_checks+=1
            n=sum(v[0] for v in ds.values());saved=math.fsum(v[1] for v in ds.values());nd=len(ds);pos=sum(v[1]>1e-9 for v in ds.values())
            score=saved/(n+64) if n>=32 and nd>=4 and 3*pos>=2*nd and saved>0 else 0.0
            target=lock['tables'][mode][cs]
            assert [n,nd,pos]==[target['events'],target['documents'],target['positive_documents']]
            assert abs(score-target['score'])<1e-10
            tables[mode][cs]=score
    assert maxcredit<1e-8
    exact_choice={}
    for h,vs in exact.items():
        selected=best([-v for v in vs])
        if hn[h]>=4 and len(hd[h])>=2 and vs[selected]>2:exact_choice[key(h)]=selected+1
    assert exact_choice==lock['exact_choice']
    full,a,b=build(fit,'FINAL',lambda i:i%2);feature=make_features(full,a,b)
    for n,h in lock['state_hashes'].items():assert sha(HERE/n)==h
    def pick(fs,mode):
        win=0;value=0.0
        for v in fs:
            x=tables[mode].get(key(dict(cells(v))[mode]),0.0)
            if x>value+1e-12:win=v[0]+1;value=x
        return win
    output=load('TEST_PROBABILITIES.json');expected=list(refmod.sequence(test));assert len(output)==len(expected)
    docscore=defaultdict(lambda:{n:{'raw':0.0,'eos':0.0} for n in ['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']})
    maxprob=0.0;featurechecks=0
    for (doc,h,y),event in zip(expected,output):
        assert [doc,list(h),y]==[event['doc'],event['h'],event['y']]
        fs=feature(h) if refmod.ishh(h) else []
        assert [list(v) for v in fs]==event['features'];featurechecks+=len(fs)
        choices={'BASE':0,'GLOBAL':lock['global_choice'],'EXACT':exact_choice.get(key(h),0),
                 'SUPPORT':pick(fs,'SUPPORT'),'AGREEMENT':pick(fs,'AGREEMENT'),'QUERY_MATCH':pick(fs,'QUERY_MATCH'),'WRONG_QUERY':pick(fs,'WRONG_QUERY')}
        assert choices==event['choices']
        qs=full.probabilities(h,y)[bi]
        for n,j in choices.items():
            maxprob=max(maxprob,abs(qs[j]-event['probabilities'][n]))
            docscore[doc][n]['eos' if y==0x110000 else 'raw']-=math.log2(qs[j])
    target=load('DOCUMENT_SCORES.json');result=load('RESULT.json');raw=sum(len(r['text']) for r in test)
    for doc,arms in docscore.items():
        for name,vs in arms.items():
            for kind,v in vs.items():assert abs(v-target[doc][name][kind])<1e-7
    bpc={n:math.fsum(v[n]['raw'] for v in docscore.values())/raw for n in result['raw_bpc']}
    assert max(abs(v-result['raw_bpc'][n]) for n,v in bpc.items())<1e-10 and maxprob<1e-12
    passed=bpc['BASE']-bpc['QUERY_MATCH']>=.01 and bpc['AGREEMENT']-bpc['QUERY_MATCH']>=.005 and bpc['WRONG_QUERY']-bpc['QUERY_MATCH']>=.005
    assert result['status']==('LIMITED_SIGNAL_COMPONENT' if passed else 'NO_GAIN_IN_SCOPE')
    for p,h in manifest['prior_input_hashes'].items():assert sha(Path(p))==h
    for p,h in manifest['protected'].items():assert sha(Path(p))==h
    assert maps==lock['wrong_query_maps']
    for name in ['OOF0','OOF1','FINAL']:
        for part in ['FULL','A','B']:
            filename=name+'_'+part+'.json'
            assert sha(HERE/filename)==sha(ROOT/'_glim_donor_agreement_20260914'/filename)
    audit={'states_equal_previous_experiment':True,'wrong_query_maps_checked':True,'status':'PASS_INDEPENDENT_STATES_FEATURES_CREDIT_SELECTION_PROBABILITIES',
      'states_checked':9,'oof_events':oof_events,'credit_doc_cells':credit_checks,'max_credit_bits_error':maxcredit,
      'max_oof_total_bits_error':maxloss,'test_features':featurechecks,'test_probabilities':len(output)*7,
      'max_probability_error':maxprob,'document_overlap':0,'paragraph_overlap':0,'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
if __name__=='__main__':main()
