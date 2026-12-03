import hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
U=1112065;BETAS=[4,16,64]
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def records(n):return [json.loads(s) for s in (HERE/n).read_text(encoding='utf8').splitlines()]
def key(v):return ','.join(str(x) for x in v)
def sequence(rs):
    for r in rs:
        text=[-2,-1]+[ord(c) for c in r['text']]+[0x110000]
        for a,b,y in zip(text,text[1:],text[2:]):yield r['document_id'],(a,b),y
def ishh(h):return 0xAC00<=h[0]<=0xD7A3 and 0xAC00<=h[1]<=0xD7A3
ROLE=[]
for j,size in enumerate([19,21,28]):
    lane=[]
    for v in range(size):
        bits=encode_syllable(chr(0xAC00+[v*588,v*28,v][j]))
        lane.append(int([bits[:21],bits[21:35],bits[35:]][j],2))
    ROLE.append(lane)
KEYCACHE={}
def addresses(h):
    if h not in KEYCACHE:
        fs=[]
        for c in h:
            n=c-0xAC00
            fs.extend([ROLE[0][n//588],ROLE[1][n//28%21],ROLE[2][n%28]])
        KEYCACHE[h]=[tuple(v for j,v in enumerate(fs) if j!=d) for d in range(6)]
    return KEYCACHE[h]
class Reference:
    def __init__(self,rs,filename):
        triples=Counter((h[0],h[1],y) for _,h,y in sequence(rs))
        self.globalc=Counter();self.one=defaultdict(Counter);self.two=defaultdict(Counter)
        self.groups=[defaultdict(Counter) for d in range(6)]
        for (a,b,y),n in triples.items():
            self.globalc[y]+=n;self.one[b][y]+=n;self.two[a,b][y]+=n
            if ishh((a,b)):
                for d,k in enumerate(addresses((a,b))):self.groups[d][k][y]+=n
        self.ntotal=sum(self.globalc.values())
        self.n1={h:sum(row.values()) for h,row in self.one.items()}
        self.n2={h:sum(row.values()) for h,row in self.two.items()}
        self.ng=[{k:sum(row.values()) for k,row in g.items()} for g in self.groups]
        state=load(filename)
        convert=lambda row:{str(k):n for k,n in row.items()}
        assert state['global']==convert(self.globalc)
        assert state['one']=={str(h):convert(row) for h,row in self.one.items()}
        assert state['two']=={key(h):convert(row) for h,row in self.two.items()}
        assert state['groups']==[{key(k):convert(row) for k,row in g.items()} for g in self.groups]
    def probabilities(self,h,y):
        prior=(self.globalc[y]+8/U)/(self.ntotal+8)
        m=self.n1.get(h[1],0)
        lower=self.one.get(h[1],{}).get(y,0)/(m+16)+16/(m+16)*prior
        n=self.n2.get(h,0);ny=self.two.get(h,{}).get(y,0)
        shared=[lower]*6
        if ishh(h):
            for d,k in enumerate(addresses(h)):
                count=self.groups[d].get(k,{}).get(y,0)-ny
                size=self.ng[d].get(k,0)-n
                assert count>=0 and size>=0
                shared[d]=count/(size+32)+32/(size+32)*lower
        return [[ny/(n+b)+b/(n+b)*lower]+[ny/(n+b)+b/(n+b)*g for g in shared] for b in BETAS]
def choose(v):
    winner=0
    for j in range(1,len(v)):
        if v[j]<v[winner]-1e-9:winner=j
    return winner
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    start=load('START.json');execstart=load('EXECUTION_START.json')
    for p,h in start['protected'].items():assert sha(Path(p))==h
    for p,h in execstart['code_hashes'].items():assert sha(HERE/p)==h
    for p,h in execstart['input_hashes'].items():assert sha(HERE/p)==h
    fit=records('FIT.jsonl');test=records('DEVTEST.jsonl')
    assert not {r['document_id'] for r in fit}&{r['document_id'] for r in test}
    original=[json.loads(x) for x in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
    ids=sorted({r['document_id'] for r in original},key=lambda d:hashlib.sha256(('sharing-exception-97901|'+d).encode()).hexdigest())
    assert [{k:v for k,v in r.items() if k!='fold'} for r in fit]==[r for r in original if r['document_id'] in ids[:38]]
    assert test==[r for r in original if r['document_id'] in ids[38:]]
    assert all(r['fold']==ids[:38].index(r['document_id'])%2 for r in fit)
    totals=[[0.0]*7 for _ in BETAS];regret=defaultdict(lambda:[[0.0]*6 for _ in BETAS]);nh=Counter()
    oof_events=0
    for f in [0,1]:
        ref=Reference([r for r in fit if r['fold']!=f],f'STATE_OOF_{f}.json')
        for _,h,y in sequence([r for r in fit if r['fold']==f]):
            losses=[[-math.log2(q) for q in row] for row in ref.probabilities(h,y)]
            for i,row in enumerate(losses):
                for j,v in enumerate(row):totals[i][j]+=v
                if ishh(h):
                    for d in range(6):regret[h][i][d]+=row[d+1]-row[0]
            if ishh(h):nh[h]+=1
            oof_events+=1
        del ref
    oof=load('OOF.json');lock=load('MODEL_LOCK.json')
    maxbits=max(abs(totals[i][j]-oof['all_losses'][i][j]) for i in range(3) for j in range(7))
    assert maxbits<1e-7
    bi=choose([v[0] for v in totals]);d=choose(totals[bi][1:])
    assert BETAS[bi]==lock['beta'] and d==lock['field']
    ex=sorted((h for h,v in regret.items() if v[bi][d]>2),key=lambda h:(-regret[h][bi][d],h))[:1024]
    assert [list(h) for h in ex]==lock['exceptions']
    assert dict(nh)=={tuple(map(int,k.split(','))):v for k,v in oof['event_counts'].items()}
    assert max(abs(regret[h][bi][d]-oof['regret'][key(h)]) for h in regret)<1e-8
    ref=Reference(fit,'STATE_FULL.json')
    bins=defaultdict(list)
    for h in nh:bins[ref.n2[h].bit_length()-1].append(h)
    required=Counter(ref.n2[h].bit_length()-1 for h in ex)
    matched=[]
    for b,n in sorted(required.items()):matched+=sorted(bins[b],key=lambda h:hashlib.sha256(('97903|'+key(h)).encode()).hexdigest())[:n]
    assert [list(h) for h in matched]==lock['matched']
    assert sha(HERE/'STATE_FULL.json')==lock['state_sha256']
    ex=set(ex);matched=set(matched);events=load('TEST_PROBABILITIES.json')
    docscore=defaultdict(lambda:{n:{'raw_bits':0.0,'eos_bits':0.0} for n in ['BASE','ALWAYS','ADAPT','MATCHED']})
    maxprob=0;checked=0
    expected=list(sequence(test));assert len(expected)==len(events)
    for (doc,h,y),event in zip(expected,events):
        assert [doc,list(h),y]==[event['doc'],event['h'],event['y']]
        vals=ref.probabilities(h,y)[bi];base,share=vals[0],vals[d+1]
        ps={'BASE':base,'ALWAYS':share,'ADAPT':base if h in ex else share,'MATCHED':base if h in matched else share}
        for name,q in ps.items():
            maxprob=max(maxprob,abs(q-event['prob'][name]));checked+=1
            docscore[doc][name]['eos_bits' if y==0x110000 else 'raw_bits']-=math.log2(q)
    actual=load('DOCUMENT_SCORES.json');result=load('RESULT.json');nraw=sum(len(r['text']) for r in test)
    for doc,arms in docscore.items():
        for name,v in arms.items():
            for k,val in v.items():assert abs(val-actual[doc][name][k])<1e-7
    bpc={name:math.fsum(v[name]['raw_bits'] for v in docscore.values())/nraw for name in result['raw_bpc']}
    assert max(abs(v-result['raw_bpc'][name]) for name,v in bpc.items())<1e-10
    gain={name:bpc[name]-bpc['ADAPT'] for name in ['BASE','ALWAYS','MATCHED']}
    passed=gain['BASE']>=.01 and gain['ALWAYS']>=.01 and gain['MATCHED']>=.005
    assert result['status']==('LIMITED_SIGNAL_COMPONENT' if passed else 'NO_GAIN_IN_SCOPE')
    # All explicit output mass plus the uniform tail; exact support includes all group outputs.
    support=list(ref.globalc);unseen=0x10FFFE
    while unseen in ref.globalc:unseen-=1
    cases=[(-2,-1)]+list(sorted(ex))[:2]+[h for h in ref.two if ishh(h) and h not in ex][:2]
    normerror=0
    for h in cases:
        sums=[0.0]*7
        for y in support:
            row=ref.probabilities(h,y)[bi]
            for j,q in enumerate(row):sums[j]+=q
        tail=ref.probabilities(h,unseen)[bi]
        normerror=max(normerror,max(abs(sums[j]+(U-len(support))*tail[j]-1) for j in range(7)))
    assert maxprob<1e-12 and normerror<1e-10
    for p,h in start['protected'].items():assert sha(Path(p))==h
    out={'status':'PASS_INDEPENDENT_COUNTERS_SELECTION_PROBABILITIES','oof_events':oof_events,
      'oof_candidate_loss_totals':21,'max_oof_bits_error':maxbits,'test_probabilities':checked,
      'max_probability_error':maxprob,'max_normalization_error':normerror,'document_score_checks':len(actual)*8,
      'exceptions_checked':len(ex),'matched_checked':len(matched),'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps(out))
if __name__=='__main__':main()
