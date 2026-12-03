from pathlib import Path
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'_glim_donor_agreement_20260914'
def change(s,a,b):
    assert a in s,a
    return s.replace(a,b)
def main():
    for name in ['run.py','audit.py','prepare.py','watch.py']:
        assert not (HERE/name).exists()
        s=(OLD/name).read_text(encoding='utf8')
        if name in ['prepare.py','audit.py']:
            s=s.replace('donor-agreement-98001:','query-compatibility-98101:')
        if name=='prepare.py':
            s=change(s,'    ids=set();paragraphs=set();prior={}',"    inputs.append(ROOT/'_glim_donor_agreement_20260914/TEST.jsonl')\n    ids=set();paragraphs=set();prior={}")
        if name=='run.py':
            start=s.index('    def feature_fn(');end=s.index('    totals=',start)
            s=s[:start]+PRIMARY+s[end:]
            s=change(s,"for mode,c in [('SUPPORT',v[:3]),('AGREEMENT',v)]:",'for mode,c in cells(v):')
            s=change(s,"c=v[:3] if mode=='SUPPORT' else v",'c=dict(cells(v))[mode]')
            s=s.replace("['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT']","['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']")
            s=change(s,"'AGREEMENT':select(fs,'AGREEMENT')}","'AGREEMENT':select(fs,'AGREEMENT'),'QUERY_MATCH':select(fs,'QUERY_MATCH'),'WRONG_QUERY':select(fs,'WRONG_QUERY')}")
            s=change(s,"bpc[n]-bpc['AGREEMENT'] for n in names if n!='AGREEMENT'","bpc[n]-bpc['QUERY_MATCH'] for n in names if n!='QUERY_MATCH'")
            s=change(s,"gain['BASE']>=.01 and gain['SUPPORT']>=.005","gain['BASE']>=.01 and gain['AGREEMENT']>=.005 and gain['WRONG_QUERY']>=.005")
            s=s.replace("'gains_agreement':gain","'gains_query_match':gain")
            s=change(s,"'document_order':ids,","'document_order':ids,'wrong_query_maps':maps,")
        if name=='audit.py':
            start=s.index('    def make_features(');end=s.index('    totals=',start)
            s=s[:start]+REFERENCE+s[end:]
            s=s.replace("['SUPPORT','AGREEMENT']","['SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']")
            s=change(s,"for mode,cell in [('SUPPORT',v[:3]),('AGREEMENT',v)]:",'for mode,cell in cells(v):')
            s=change(s,"key(v[:3] if mode=='SUPPORT' else v)",'key(dict(cells(v))[mode])')
            s=s.replace("['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT']","['BASE','GLOBAL','EXACT','SUPPORT','AGREEMENT','QUERY_MATCH','WRONG_QUERY']")
            s=change(s,"'AGREEMENT':pick(fs,'AGREEMENT')}","'AGREEMENT':pick(fs,'AGREEMENT'),'QUERY_MATCH':pick(fs,'QUERY_MATCH'),'WRONG_QUERY':pick(fs,'WRONG_QUERY')}")
            s=change(s,"passed=bpc['BASE']-bpc['AGREEMENT']>=.01 and bpc['SUPPORT']-bpc['AGREEMENT']>=.005","passed=bpc['BASE']-bpc['QUERY_MATCH']>=.01 and bpc['AGREEMENT']-bpc['QUERY_MATCH']>=.005 and bpc['WRONG_QUERY']-bpc['QUERY_MATCH']>=.005")
            s=s.replace("'test_probabilities':len(output)*5","'test_probabilities':len(output)*7")
            s=change(s,"audit={'status':", "assert maps==lock['wrong_query_maps']\n    for name in ['OOF0','OOF1','FINAL']:\n        for part in ['FULL','A','B']:\n            filename=name+'_'+part+'.json'\n            assert sha(HERE/filename)==sha(ROOT/'_glim_donor_agreement_20260914'/filename)\n    audit={'states_equal_previous_experiment':True,'wrong_query_maps_checked':True,'status':")
        (HERE/name).write_text(s,encoding='utf8')
    print('CREATED_FOUR_SCRIPTS')

PRIMARY='''    maps=[]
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
'''

REFERENCE='''    maps=[]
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
'''
if __name__=='__main__':main()
