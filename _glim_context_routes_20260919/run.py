import hashlib,json,math,struct,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def dump(n,x):(HERE/n).write_text(json.dumps(x,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def sig(x):
    if x<0:z=math.exp(x);return z/(1+z)
    return 1/(1+math.exp(-x))
def best(xs):
    k=-1;v=0.
    for i,x in enumerate(xs):
        if x<v-1e-9:k=i;v=x
    return k
class Learner:
    def __init__(self,codes,pairs):
        self.codes=codes;self.pairs=pairs;self.c0=Counter();self.c1=defaultdict(Counter);self.c2=defaultdict(Counter)
        self.n0=0;self.n1=Counter();self.n2=Counter();self.hh=Counter();self.nh=0
        self.cs={s:[[Counter() for _ in range(4)] for _ in pairs] for s in codes}
        self.ns={s:[[0]*4 for _ in pairs] for s in codes};self.odds={s:[[0.]*4 for _ in pairs] for s in codes};self.scores={s:[0.]*len(pairs) for s in codes}
        self.context_scores={n:[[0.]*len(pairs) for _ in range(4)] for n in codes}
    def read(self,h,y):
        p0=(self.c0[y]+8/1112065)/(self.n0+8);p1=(self.c1.get(h[1],{}).get(y,0)+16*p0)/(self.n1[h[1]]+16)
        count=self.c2.get(h,{}).get(y,0);den=self.n2[h]+64;base=(count+64*p1)/den
        bank={};updates={}
        if all(0xac00<=c<=0xd7a3 for c in h):
            prior=(self.hh[y]+32*p0)/(self.nh+32)
            for name,code in self.codes.items():
                ca,cb=code[h[0]],code[h[1]];qs=[];us=[]
                for j,(i,k) in enumerate(self.pairs):
                    b=2*((ca>>i)&1)+((cb>>k)&1);rel=(self.cs[name][j][b][y]+32*prior)/(self.ns[name][j][b]+32)
                    q=(count+64*(.75*p1+.25*rel))/den;w=sig(self.odds[name][j][b]);p=(1-w)*base+w*q
                    qs.append(p);us.append((b,q))
                bank[name]=qs;updates[name]=us
        return base,bank,updates
    def observe(self,h,y,base,bank,up):
        for name,us in up.items():
            context=us[0][0]
            for j,(b,q) in enumerate(us):
                self.scores[name][j]+=math.log2(base/bank[name][j]);self.odds[name][j][b]+=math.log(q/base)
                self.context_scores[name][context][j]+=math.log2(base/bank[name][j])
                self.cs[name][j][b][y]+=1;self.ns[name][j][b]+=1
        if up:self.hh[y]+=1;self.nh+=1
        self.c0[y]+=1;self.c1[h[1]][y]+=1;self.c2[h][y]+=1;self.n0+=1;self.n1[h[1]]+=1;self.n2[h]+=1
    def export(self):
        return {'global':self.c0,'one':{str(k):v for k,v in self.c1.items()},'two':{f'{h[0]},{h[1]}':v for h,v in self.c2.items()},
                'hh':self.hh,'groups':self.cs,'odds':self.odds,'scores':self.scores,'context_scores':self.context_scores,'events':self.n0}
def events(rs):
    for r in rs:
        h=(-2,-1)
        for y in list(map(ord,r['text']))+[0x110000]:yield r['document_id'],h,y;h=(h[1],y)
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();manifest=json.loads((HERE/'MANIFEST.json').read_text(encoding='utf8'))
    dump('START.json',{'manifest':sha(HERE/'MANIFEST.json'),'code':{p.name:sha(p) for p in HERE.glob('*.py')},'contract':sha(HERE/'CONTRACT.md')})
    true={c:int(encode_syllable(chr(c)),2) for c in range(0xac00,0xd7a4)};seq=sorted(true,key=lambda c:hashlib.sha256(f'stream-code-98302|{c}'.encode()).digest())
    shuffle={c:true[seq[(i+1)%len(seq)]] for i,c in enumerate(seq)};codes={'TRUE':true,'SHUFFLE':shuffle}
    active=[i for i in range(58) if len({(v>>i)&1 for v in true.values()})==2]
    pool=sorted(((i,j) for i in active for j in active if (i,j)!=(10,15)),key=lambda p:hashlib.sha256(f'route-pair-98502|{p[0]},{p[1]}'.encode()).digest())
    pairs=[(10,15)]+pool[:63];assert len(pairs)==64
    decode={v:c for c,v in true.items()}
    def arrive(y):
        if y not in true:return y
        n=0
        for bit in f'{true[y]:058b}':n=(n<<1)|int(bit)
        return decode[n]
    assert all(arrive(c)==c for c in true)
    rs=[json.loads(s) for s in (HERE/'FIT.jsonl').read_text(encoding='utf8').splitlines()]
    ids=sorted({r['document_id'] for r in rs},key=lambda d:hashlib.sha256(('stream-doc-98301|'+d).encode()).digest());rank={d:i for i,d in enumerate(ids)}
    warm=[r for r in rs if rank[r['document_id']]<26];warm.sort(key=lambda r:rank[r['document_id']])
    state=Learner(codes,pairs);choices=[];names=['BASE','FIXED_TRUE','GLOBAL_TRUE','LOCK_CONTEXT_TRUE','GLOBAL_SHUFFLE','CONTEXT_TRUE','CONTEXT_SHUFFLE'];scores=defaultdict(lambda:{n:{'raw':0.,'eos':0.} for n in names});outs=[];trace_rows=0;raw=0
    with (HERE/'BANK_TRACE.bin').open('wb') as trace:
        for doc,h,y in events(warm):
            base,bank,up=state.read(h,y)
            if bank:trace.write(struct.pack('<128d',*(bank['TRUE']+bank['SHUFFLE'])));trace_rows+=1
            actual=arrive(y);assert actual==y;state.observe(h,actual,base,bank,up)
        dump('WARM_STATE.json',state.export());
        oldwarm=json.loads((ROOT/'_glim_learned_bit_routes_20260918/WARM_STATE.json').read_text(encoding='utf8'))
        normalized=json.loads((HERE/'WARM_STATE.json').read_text(encoding='utf8'))
        assert all(normalized[k]==v for k,v in oldwarm.items())
        locked=[best(v) for v in state.context_scores['TRUE']]
        dump('MODEL_LOCK.json',{'pairs':pairs,'active_bits':active,'warm_documents':ids[:26],'warm_state_sha256':sha(HERE/'WARM_STATE.json'),
          'warm_choice':locked,'test_sha256':manifest['test_sha256'],'test_parsed':False,'true_codes':true,'shuffle_codes':shuffle})
        test=[json.loads(s) for s in (HERE/'TEST.jsonl').read_text(encoding='utf8').splitlines()];previous=None
        for doc,h,y in events(test):
            if doc!=previous:
                selected={name:best(v) for name,v in state.scores.items()};choices.append({'doc':doc,'prior_events':state.n0,'choices':selected,'score_before':{n:v[:] for n,v in state.scores.items()},'context_choices':{n:[best(v) for v in vv] for n,vv in state.context_scores.items()},'context_score_before':{n:[v[:] for v in vv] for n,vv in state.context_scores.items()}});previous=doc
            base,bank,up=state.read(h,y)
            if bank:trace.write(struct.pack('<128d',*(bank['TRUE']+bank['SHUFFLE'])));trace_rows+=1
            def pick(name,j):return bank[name][j] if bank and j>=0 else base
            conditions={n:up[n][0][0] for n in up}
            conditional=choices[-1]['context_choices']
            ps={'BASE':base,'FIXED_TRUE':pick('TRUE',0),'GLOBAL_TRUE':pick('TRUE',selected['TRUE']),'LOCK_CONTEXT_TRUE':pick('TRUE',locked[conditions['TRUE']]) if bank else base,'GLOBAL_SHUFFLE':pick('SHUFFLE',selected['SHUFFLE']),'CONTEXT_TRUE':pick('TRUE',conditional['TRUE'][conditions['TRUE']]) if bank else base,'CONTEXT_SHUFFLE':pick('SHUFFLE',conditional['SHUFFLE'][conditions['SHUFFLE']]) if bank else base}
            kind='eos' if y==0x110000 else 'raw';raw+=kind=='raw'
            for n,p in ps.items():scores[doc][n][kind]-=math.log2(p)
            outs.append({'doc':doc,'h':h,'y':y,'prior_events':state.n0,'probabilities':ps})
            actual=arrive(y);assert actual==y;state.observe(h,actual,base,bank,up)
    bpc={n:sum(v[n]['raw'] for v in scores.values())/raw for n in names};gain={n:v-bpc['CONTEXT_TRUE'] for n,v in bpc.items() if n!='CONTEXT_TRUE'}
    result={'status':'LIMITED_CONTEXT_ROUTE_SIGNAL' if all(gain[n]>=.01 for n in ['BASE','FIXED_TRUE','GLOBAL_TRUE','CONTEXT_SHUFFLE']) else 'NO_GAIN_IN_SCOPE',
       'raw_bpc':bpc,'gains_context_true':gain,'continued_selection_signal':gain['LOCK_CONTEXT_TRUE']>=.005,'raw_characters':raw,'events':len(outs),'documents':len(choices),
       'warm_choice':locked,'warm_pairs':[pairs[j] if j>=0 else None for j in locked],'final_choices':{n:best(v) for n,v in state.scores.items()},'final_context_choices':{n:[best(v) for v in vv] for n,vv in state.context_scores.items()},'trace_rows':trace_rows,
       'eos_bits':{n:sum(v[n]['eos'] for v in scores.values()) for n in names},'stage2_percent':83}
    dump('FINAL_STATE.json',state.export());dump('DOCUMENT_CHOICES.json',choices);dump('DOCUMENT_SCORES.json',scores);dump('PREDICTIONS.json',outs);dump('RESULT.json',result);print(json.dumps(result))
if __name__=='__main__':main()
