import hashlib,json,math,struct,sys
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sig(x):
    if x>=0:return 1/(1+math.exp(-x))
    v=math.exp(x);return v/(1+v)
def choose(scores):
    result=-1;value=0.
    for i,s in enumerate(scores):
        if s<value-1e-9:result=i;value=s
    return result
class Reference:
    def __init__(self,codes,pairs):
        self.codes=codes;self.pairs=pairs;self.globalc=Counter();self.one=defaultdict(Counter);self.two=defaultdict(Counter)
        self.n=0;self.n1=Counter();self.n2=Counter();self.hh=Counter();self.nh=0
        self.groups={n:[Counter() for _ in range(256)] for n in codes};self.total={n:[0]*256 for n in codes}
        self.credit={n:[0.]*256 for n in codes};self.loss={n:[0.]*64 for n in codes}
        self.condition_loss={n:[[0.]*64 for _ in range(4)] for n in codes}
    def probabilities(self,h,y):
        p0=self.globalc[y]/(self.n+8)+8/(self.n+8)/1112065
        p1=self.one.get(h[1],{}).get(y,0)/(self.n1[h[1]]+16)+16/(self.n1[h[1]]+16)*p0
        own=self.two.get(h,{}).get(y,0)/(self.n2[h]+64);scale=64/(self.n2[h]+64);base=own+scale*p1
        banks={};metadata={}
        if min(h)>=0xac00 and max(h)<=0xd7a3:
            prior=self.hh[y]/(self.nh+32)+32/(self.nh+32)*p0
            for name,code in self.codes.items():
                values=[];meta=[]
                for j,(older,newer) in enumerate(self.pairs):
                    k=j*4+2*bool(code[h[0]]&(1<<older))+bool(code[h[1]]&(1<<newer))
                    rel=self.groups[name][k][y]/(self.total[name][k]+32)+32/(self.total[name][k]+32)*prior
                    expert=own+scale*(3*p1+rel)/4;weight=sig(self.credit[name][k]);pred=base+weight*(expert-base)
                    values.append(pred);meta.append((k,expert))
                banks[name]=values;metadata[name]=meta
        return base,banks,metadata
    def observe(self,h,y,base,banks,meta):
        for name,ms in meta.items():
            code=self.codes[name];condition=2*int(bool(code[h[0]]&(1<<10)))+int(bool(code[h[1]]&(1<<15)))
            for j,(k,q) in enumerate(ms):
                self.loss[name][j]+=math.log2(base)-math.log2(banks[name][j]);self.credit[name][k]+=math.log(q)-math.log(base)
                self.condition_loss[name][condition][j]+=math.log2(base)-math.log2(banks[name][j])
                self.groups[name][k][y]+=1;self.total[name][k]+=1
        if meta:self.hh[y]+=1;self.nh+=1
        self.globalc[y]+=1;self.one[h[1]][y]+=1;self.two[h][y]+=1;self.n+=1;self.n1[h[1]]+=1;self.n2[h]+=1
    def check(self,state):
        cv=lambda co:{str(k):v for k,v in co.items()}
        assert cv(self.globalc)==state['global'] and cv(self.hh)==state['hh'] and self.n==state['events']
        assert {str(k):cv(v) for k,v in self.one.items()}==state['one']
        assert {f'{h[0]},{h[1]}':cv(v) for h,v in self.two.items()}==state['two']
        err=0.
        for name in self.groups:
            for j in range(64):
                for b in range(4):
                    assert cv(self.groups[name][4*j+b])==state['groups'][name][j][b]
                    err=max(err,abs(self.credit[name][4*j+b]-state['odds'][name][j][b]))
                err=max(err,abs(self.loss[name][j]-state['scores'][name][j]))
        for name,rows in self.condition_loss.items():
            for b,vs in enumerate(rows):
                for j,v in enumerate(vs):err=max(err,abs(v-state['context_scores'][name][b][j]))
        return err
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();m=load('MANIFEST.json');start=load('START.json');lock=load('MODEL_LOCK.json');r=load('RESULT.json')
    assert sha(HERE/'MANIFEST.json')==start['manifest'] and sha(HERE/'CONTRACT.md')==start['contract']==m['contract_sha256']
    for p,h in start['code'].items():assert sha(HERE/p)==h
    for p,h in m['protected'].items():assert sha(Path(p))==h
    oldids=set();oldtexts=set()
    def records(path):return [json.loads(x) for x in path.read_text(encoding='utf8').splitlines()]
    for p,h in m['prior_input_hashes'].items():
        assert sha(Path(p))==h
        for row in records(Path(p)):
            oldids.add(row['document_id'])
            if row['text'].strip():oldtexts.add(row['text'])
    assert sha(HERE/'TEST.jsonl')==m['test_sha256'] and sha(HERE/'FIT.jsonl')==m['fit_sha256']
    test=records(HERE/'TEST.jsonl');assert not {x['document_id'] for x in test}&oldids;assert not {x['text'] for x in test if x['text'].strip()}&oldtexts
    docs=defaultdict(list)
    for row in test:docs[row['document_id']].append(row['text'])
    assert list(docs)==[d['id'] for d in m['test_documents']]
    for d in m['test_documents']:
        hh=hashlib.sha256()
        for txt in docs[d['id']]:
            v=txt.encode('utf8');hh.update(struct.pack('<Q',len(v)));hh.update(v)
        assert hh.hexdigest()==d['content_sha256']
        assert int(hashlib.sha256(('context-routes-98601:'+hh.hexdigest()).encode()).hexdigest(),16)%5==0
    lanes=[]
    for j,size in enumerate([19,21,28]):
        values=[]
        for z in range(size):
            bits=encode_syllable(chr(0xac00+[z*588,z*28,z][j]));values.append(int([bits[:21],bits[21:35],bits[35:]][j],2))
        lanes.append(values)
    true={c:(lanes[0][(c-0xac00)//588]<<37)|(lanes[1][(c-0xac00)//28%21]<<23)|lanes[2][(c-0xac00)%28] for c in range(0xac00,0xd7a4)}
    assert all(v==int(encode_syllable(chr(c)),2) for c,v in true.items())
    seq=sorted(true,key=lambda c:hashlib.sha256(f'stream-code-98302|{c}'.encode()).hexdigest());shuf=dict(zip(seq,[true[c] for c in seq[1:]+seq[:1]]));codes={'TRUE':true,'SHUFFLE':shuf}
    assert {str(k):v for k,v in true.items()}==lock['true_codes'] and {str(k):v for k,v in shuf.items()}==lock['shuffle_codes']
    active=[i for i in range(58) if 0<sum(bool(v&(1<<i)) for v in true.values())<11172]
    pairs=[[10,15]]+list(map(list,sorted(((i,j) for i in active for j in active if (i,j)!=(10,15)),key=lambda p:hashlib.sha256(f'route-pair-98502|{p[0]},{p[1]}'.encode()).hexdigest())[:63]))
    assert pairs==lock['pairs'] and active==lock['active_bits']
    fit=records(HERE/'FIT.jsonl');ids=sorted({x['document_id'] for x in fit},key=lambda d:hashlib.sha256(('stream-doc-98301|'+d).encode()).hexdigest());rank={d:i for i,d in enumerate(ids)}
    warm=[row for row in fit if rank[row['document_id']]<26];warm.sort(key=lambda row:rank[row['document_id']]);assert ids[:26]==lock['warm_documents']
    def events(rs):
        for row in rs:
            seq=[-2,-1,*map(ord,row['text']),0x110000]
            for a,b,y in zip(seq,seq[1:],seq[2:]):yield row['document_id'],(a,b),y
    ref=Reference(codes,pairs);maxp=0.;traces=0;crediterr=0.;output=load('PREDICTIONS.json');choices=load('DOCUMENT_CHOICES.json');observed=[];scores=defaultdict(lambda:defaultdict(Counter))
    with (HERE/'BANK_TRACE.bin').open('rb') as trace:
        def checktrace(bank):
            nonlocal maxp,traces
            if bank:
                raw=trace.read(1024);assert len(raw)==1024;values=struct.unpack('<128d',raw);traces+=1
                maxp=max(maxp,max(abs(p-q) for p,q in zip(values,bank['TRUE']+bank['SHUFFLE'])))
        for doc,h,y in events(warm):
            base,bank,meta=ref.probabilities(h,y);checktrace(bank);ref.observe(h,y,base,bank,meta)
        crediterr=ref.check(load('WARM_STATE.json'));fixed=[choose(v) for v in ref.condition_loss['TRUE']];assert fixed==lock['warm_choice']
        old=json.loads((ROOT/'_glim_stream_learning_20260917/WARM_STATE.json').read_text(encoding='utf8'));ws=load('WARM_STATE.json')
        assert all(ws[k]==old[k] for k in ['global','one','two','hh','events'])
        assert ws['groups']['TRUE'][0]==old['groups']['TRUE'] and ws['groups']['SHUFFLE'][0]==old['groups']['SHUFFLE']
        older=json.loads((ROOT/'_glim_learned_bit_routes_20260918/WARM_STATE.json').read_text(encoding='utf8'))
        assert all(ws[k]==v for k,v in older.items())
        last=None;index=0
        for doc,h,y in events(test):
            if doc!=last:
                selected={n:choose(v) for n,v in ref.loss.items()};item=choices[len(observed)];assert item['doc']==doc and item['prior_events']==ref.n and item['choices']==selected
                assert item['context_choices']=={n:[choose(v) for v in vv] for n,vv in ref.condition_loss.items()}
                crediterr=max(crediterr,max(abs(v-item['context_score_before'][n][b][j]) for n,rows in ref.condition_loss.items() for b,vs in enumerate(rows) for j,v in enumerate(vs)))
                crediterr=max(crediterr,max(abs(v-item['score_before'][n][j]) for n,vs in ref.loss.items() for j,v in enumerate(vs)));observed.append(item);last=doc
            base,bank,meta=ref.probabilities(h,y);checktrace(bank)
            def pick(n,j):return bank[n][j] if bank and j>=0 else base
            conditions={n:(2*int(bool(code[h[0]]&(1<<10)))+int(bool(code[h[1]]&(1<<15)))) for n,code in codes.items()} if bank else {}
            conditional=observed[-1]['context_choices']
            ps={'BASE':base,'FIXED_TRUE':pick('TRUE',0),'GLOBAL_TRUE':pick('TRUE',selected['TRUE']),'LOCK_CONTEXT_TRUE':pick('TRUE',fixed[conditions['TRUE']]) if bank else base,'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE']),'CONTEXT_TRUE':pick('TRUE',conditional['TRUE'][conditions['TRUE']]) if bank else base,'CONTEXT_SHUFFLE':pick('SHUFFLE',conditional['SHUFFLE'][conditions['SHUFFLE']]) if bank else base}
            e=output[index];assert [doc,list(h),y,ref.n]==[e['doc'],e['h'],e['y'],e['prior_events']]
            for n,p in ps.items():maxp=max(maxp,abs(p-e['probabilities'][n]));scores[doc][n]['eos' if y==0x110000 else 'raw']-=math.log2(p)
            ref.observe(h,y,base,bank,meta);index+=1
        assert not trace.read(1)
    assert index==len(output)==r['events'] and len(observed)==len(choices) and traces==r['trace_rows']
    crediterr=max(crediterr,ref.check(load('FINAL_STATE.json')));target=load('DOCUMENT_SCORES.json')
    maxloss=max(abs(v-target[d][n][k]) for d,arms in scores.items() for n,vs in arms.items() for k,v in vs.items())
    assert maxp<1e-12 and crediterr<1e-7 and maxloss<1e-7
    bpc={n:sum(v[n]['raw'] for v in scores.values())/r['raw_characters'] for n in r['raw_bpc']}
    assert max(abs(v-r['raw_bpc'][n]) for n,v in bpc.items())<1e-10
    passed=all(bpc[n]-bpc['CONTEXT_TRUE']>=.01 for n in ['BASE','FIXED_TRUE','GLOBAL_TRUE','CONTEXT_SHUFFLE'])
    assert r['status']==('LIMITED_CONTEXT_ROUTE_SIGNAL' if passed else 'NO_GAIN_IN_SCOPE')
    assert r['continued_selection_signal']==(bpc['LOCK_CONTEXT_TRUE']-bpc['CONTEXT_TRUE']>=.005)
    for p,h in m['protected'].items():assert sha(Path(p))==h
    audit={'status':'PASS_INDEPENDENT_ALL_CANDIDATE_PREQUENTIAL_REPLAY','bank_probabilities_checked':128*traces,'reported_probabilities_checked':7*index,
        'max_probability_error':maxp,'max_credit_score_error':crediterr,'max_document_bits_error':maxloss,'document_choices_checked':len(observed),
        'warm_all_candidates_equal_previous':True,'conditional_scores_and_choices_checked':True,'canonical_codes_checked':11172,'document_overlap':0,'paragraph_overlap':0,'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
if __name__=='__main__':main()
