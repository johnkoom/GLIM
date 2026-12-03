import hashlib,json,math,sys,copy
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
U=1112065;EOS=0x110000
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def key(h):return ','.join(map(str,h))
def sigmoid(x):
    if x>=0:return 1/(1+math.exp(-x))
    z=math.exp(x);return z/(1+z)
def branch(h,code):return 2*((code[h[0]]>>10)&1)+((code[h[1]]>>15)&1) if all(0xac00<=c<=0xd7a3 for c in h) else None
class State:
    def __init__(self):
        self.c0=Counter();self.c1=defaultdict(Counter);self.c2=defaultdict(Counter);self.n0=0;self.n1=Counter();self.n2=Counter()
        self.hh=Counter();self.nh=0;self.groups={n:[Counter() for _ in range(4)] for n in ['TRUE','SHUFFLE']}
        self.ng={n:[0]*4 for n in self.groups};self.odds={n:[0.0]*4 for n in self.groups}
    def read(self,h,y,codes,fixed=None):
        p0=(self.c0[y]+8/U)/(self.n0+8);p1=(self.c1.get(h[1],{}).get(y,0)+16*p0)/(self.n1[h[1]]+16)
        count=self.c2.get(h,{}).get(y,0);n=self.n2[h];base=(count+64*p1)/(n+64);out={'BASE':base};detail={}
        for name,code in codes.items():
            b=branch(h,code)
            if b is None:out[name]=base;continue
            prior=(self.hh[y]+32*p0)/(self.nh+32);rel=(self.groups[name][b][y]+32*prior)/(self.ng[name][b]+32)
            q=(count+64*(.75*p1+.25*rel))/(n+64);w=sigmoid(self.odds[name][b]);out[name]=(1-w)*base+w*q
            detail[name]=(b,q)
            if name=='TRUE' and fixed is not None:
                wf=sigmoid(fixed[b]);out['FIXED_CREDIT']=(1-wf)*base+wf*q
        if 'FIXED_CREDIT' not in out:out['FIXED_CREDIT']=base
        return out,detail
    def write(self,h,y,ps,detail):
        for name,(b,q) in detail.items():
            self.odds[name][b]+=math.log(q/ps['BASE']);self.groups[name][b][y]+=1;self.ng[name][b]+=1
        if detail:self.hh[y]+=1;self.nh+=1
        self.c0[y]+=1;self.c1[h[1]][y]+=1;self.c2[h][y]+=1;self.n0+=1;self.n1[h[1]]+=1;self.n2[h]+=1
    def export(self):
        return {'global':dict(self.c0),'one':{str(c):dict(v) for c,v in self.c1.items()},'two':{key(h):dict(v) for h,v in self.c2.items()},
                'hh':dict(self.hh),'groups':self.groups,'odds':self.odds,'events':self.n0}
def events(rs):
    for r in rs:
        h=(-2,-1)
        for y in list(map(ord,r['text']))+[EOS]:yield r['document_id'],h,y;h=(h[1],y)
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();inp=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl'
    assert sha(inp)=='76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    dump('START.json',{'protected':{str(p):sha(p) for p in [inp,ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md']},'code':{p.name:sha(p) for p in HERE.glob('*.py')},'contract':sha(HERE/'CONTRACT.md'),'manifest_sha256':sha(HERE/'MANIFEST.json')})
    rs=[json.loads(s) for s in inp.read_text(encoding='utf8').splitlines()]
    ids=sorted({r['document_id'] for r in rs},key=lambda d:hashlib.sha256(('stream-doc-98301|'+d).encode()).digest());rank={d:i for i,d in enumerate(ids)}
    rs.sort(key=lambda r:rank[r['document_id']]);warm=[r for r in rs if rank[r['document_id']]<26];test=[]
    true={c:int(encode_syllable(chr(c)),2) for c in range(0xac00,0xd7a4)};order=sorted(true,key=lambda c:hashlib.sha256(('stream-code-98302|'+str(c)).encode()).digest())
    shuffle={c:true[order[(i+1)%len(order)]] for i,c in enumerate(order)};codes={'TRUE':true,'SHUFFLE':shuffle};decode={v:c for c,v in true.items()}
    def arrive(y):
        if y not in true:return y
        word=0
        for digit in f'{true[y]:058b}':word=(word<<1)|int(digit)
        return decode[word]
    assert all(arrive(y)==y for y in true)
    state=State()
    for doc,h,y in events(warm):
        ps,dd=state.read(h,y,codes);actual=arrive(y);assert actual==y;state.write(h,actual,ps,dd)
    dump('WARM_STATE.json',state.export());frozen=copy.deepcopy(state);fixed=state.odds['TRUE'][:]
    assert sha(HERE/'WARM_STATE.json')==sha(ROOT/'_glim_stream_learning_20260917/WARM_STATE.json')
    manifest=json.loads((HERE/'MANIFEST.json').read_text(encoding='utf8'))
    assert sha(HERE/'TEST.jsonl')==manifest['test_sha256']
    dump('MODEL_LOCK.json',{'warm_documents':ids[:26],'evaluation_documents':[d['id'] for d in manifest['test_documents']],'fixed_credit':fixed,'warm_state_sha256':sha(HERE/'WARM_STATE.json'),
         'evaluation_started':False,'true_codes':true,'shuffle_codes':shuffle})
    test=[json.loads(line) for line in (HERE/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    names=['BASE_LIVE','BASE_FROZEN','TRUE_LIVE','TRUE_FROZEN','SHUFFLE_LIVE','TRUE_FIXED_CREDIT'];scores=defaultdict(lambda:{n:{'raw':0.,'eos':0.} for n in names});outputs=[]
    raw=0
    for doc,h,y in events(test):
        ps,dd=state.read(h,y,codes,fixed);pf,_=frozen.read(h,y,codes)
        q={'BASE_LIVE':ps['BASE'],'BASE_FROZEN':pf['BASE'],'TRUE_LIVE':ps['TRUE'],'TRUE_FROZEN':pf['TRUE'],'SHUFFLE_LIVE':ps['SHUFFLE'],'TRUE_FIXED_CREDIT':ps['FIXED_CREDIT']}
        kind='eos' if y==EOS else 'raw';raw+=kind=='raw'
        for n,p in q.items():assert p>0 and p<=1;scores[doc][n][kind]-=math.log2(p)
        outputs.append({'doc':doc,'h':h,'y':y,'probabilities':q,'prior_events':state.n0})
        actual=arrive(y);assert actual==y;state.write(h,actual,ps,dd)
    dump('FINAL_STATE.json',state.export())
    # Compare canonical serialized exports, including unchanged integer-key counters.
    frozen_hash=hashlib.sha256(json.dumps(frozen.export(),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    assert frozen_hash==sha(HERE/'WARM_STATE.json')
    bpc={n:sum(v[n]['raw'] for v in scores.values())/raw for n in names}
    gain={n:bpc[n]-bpc['TRUE_LIVE'] for n in names if n!='TRUE_LIVE'}
    result={'raw_characters':raw,'evaluation_events':len(outputs),'warm_events':frozen.n0,'warm_characters':sum(len(r['text']) for r in warm),
        'bpc':bpc,'gains_true_live':gain,'eos_bits':{n:sum(v[n]['eos'] for v in scores.values()) for n in names},
        'flow_learning_signal':gain['TRUE_FROZEN']>=.01,'bit_additional_signal':gain['BASE_LIVE']>=.01 and gain['SHUFFLE_LIVE']>=.01,
        'credit_additional_signal':gain['TRUE_FIXED_CREDIT']>=.005,'final_odds':state.odds,'final_weights':{n:list(map(sigmoid,vs)) for n,vs in state.odds.items()},
        'warm_weights':{n:list(map(sigmoid,vs)) for n,vs in frozen.odds.items()},'final_branch_counts':state.ng,'stage2_percent':83}
    dump('PREDICTIONS.json',outputs);dump('DOCUMENT_SCORES.json',scores);dump('RESULT.json',result);print(json.dumps(result))
if __name__=='__main__':main()
