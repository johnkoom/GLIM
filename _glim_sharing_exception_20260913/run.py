import hashlib,json,math,sys
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
U=1112065
BETAS=[4,16,64]
def loadrows(n):return [json.loads(s) for s in (HERE/n).read_text(encoding='utf8').splitlines()]
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def key(h):return ','.join(map(str,h))
def events(records):
    for r in records:
        a,b=-2,-1
        for y in list(map(ord,r['text']))+[0x110000]:
            yield r['document_id'],(a,b),y
            a,b=b,y
def hh(h):return all(0xAC00<=c<=0xD7A3 for c in h)
FIELDS={}
def fields(c):
    if c not in FIELDS:
        v=int(encode_syllable(chr(c)),2)
        FIELDS[c]=(v>>37,(v>>23)&16383,v&8388607)
    return FIELDS[c]
def groupkey(h,d):
    fs=fields(h[0])+fields(h[1])
    return fs[:d]+fs[d+1:]
class Model:
    def __init__(self,records):
        self.c0=Counter();self.c1=defaultdict(Counter);self.c2=defaultdict(Counter)
        for _,h,y in events(records):
            self.c0[y]+=1;self.c1[h[1]][y]+=1;self.c2[h][y]+=1
        self.n0=sum(self.c0.values());self.n1={k:sum(v.values()) for k,v in self.c1.items()};self.n2={k:sum(v.values()) for k,v in self.c2.items()}
        self.g=[defaultdict(Counter) for _ in range(6)]
        for h,row in self.c2.items():
            if hh(h):
                for d in range(6):self.g[d][groupkey(h,d)].update(row)
        self.ng=[{k:sum(v.values()) for k,v in g.items()} for g in self.g]
    def probs(self,h,y):
        p0=(self.c0.get(y,0)+8/U)/(self.n0+8)
        p1=(self.c1.get(h[1],{}).get(y,0)+16*p0)/(self.n1.get(h[1],0)+16)
        n=self.n2.get(h,0);c=self.c2.get(h,{}).get(y,0)
        gs=[]
        if hh(h):
            for d in range(6):
                k=groupkey(h,d);dn=self.ng[d].get(k,0)-n;dc=self.g[d].get(k,{}).get(y,0)-c
                assert dn>=0 and dc>=0
                gs.append((dc+32*p1)/(dn+32))
        else:gs=[p1]*6
        return [[(c+b*p1)/(n+b)]+[(c+b*g)/(n+b) for g in gs] for b in BETAS]
    def export(self):
        return {'global':dict(self.c0),'one':{str(k):dict(v) for k,v in self.c1.items()},
                'two':{key(k):dict(v) for k,v in self.c2.items()},
                'groups':[{key(k):dict(v) for k,v in g.items()} for g in self.g]}
def choose(values):
    index=0
    for i in range(1,len(values)):
        if values[i]<values[index]-1e-9:index=i
    return index
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    dump('EXECUTION_START.json',{'code_hashes':{p.name:sha(p) for p in HERE.glob('*.py')},
      'input_hashes':{n:sha(HERE/n) for n in ['FIT.jsonl','DEVTEST.jsonl','CONTRACT.md']}})
    fit=loadrows('FIT.jsonl')
    totals=[[0.0]*7 for _ in BETAS]
    regrets=defaultdict(lambda:[[0.0]*6 for _ in BETAS])
    oofcount=Counter()
    for valfold in [0,1]:
        m=Model([r for r in fit if r['fold']!=valfold]);dump(f'STATE_OOF_{valfold}.json',m.export())
        for _,h,y in events([r for r in fit if r['fold']==valfold]):
            probs=m.probs(h,y)
            losses=[[-math.log2(p) for p in row] for row in probs]
            for i,row in enumerate(losses):
                for j,v in enumerate(row):totals[i][j]+=v
                if hh(h):
                    for d in range(6):regrets[h][i][d]+=row[d+1]-row[0]
            if hh(h):oofcount[h]+=1
        del m
    bi=choose([row[0] for row in totals]);d=choose(totals[bi][1:])
    extra={h:regrets[h][bi][d] for h in regrets}
    exception=sorted((h for h in extra if extra[h]>2),key=lambda h:(-extra[h],h))[:1024]
    m=Model(fit);dump('STATE_FULL.json',m.export())
    buckets=defaultdict(list)
    for h in oofcount:buckets[m.n2[h].bit_length()-1].append(h)
    needs=Counter(m.n2[h].bit_length()-1 for h in exception)
    matched=[]
    for bucket,num in sorted(needs.items()):
        eligible=sorted(buckets[bucket],key=lambda h:hashlib.sha256(('97903|'+key(h)).encode()).hexdigest())
        matched.extend(eligible[:num])
    assert len(exception)==len(matched)
    dump('OOF.json',{'all_losses':totals,'selected_beta':BETAS[bi],'selected_field':d,
                     'regret':{key(h):v for h,v in extra.items()},'event_counts':{key(h):n for h,n in oofcount.items()}})
    dump('MODEL_LOCK.json',{'beta':BETAS[bi],'field':d,'exceptions':[list(h) for h in exception],
         'matched':[list(h) for h in matched],'state_sha256':sha(HERE/'STATE_FULL.json'),
         'evaluation_parsed':False})
    test=loadrows('DEVTEST.jsonl')
    ex=set(exception);mx=set(matched)
    scores=defaultdict(lambda:{n:{'raw_bits':0.0,'eos_bits':0.0} for n in ['BASE','ALWAYS','ADAPT','MATCHED']})
    outputs=[];hits=Counter();applied=set();nraw=0
    for doc,h,y in events(test):
        row=m.probs(h,y)[bi];base,share=row[0],row[d+1]
        ps={'BASE':base,'ALWAYS':share,'ADAPT':base if h in ex else share,'MATCHED':base if h in mx else share}
        kind='eos_bits' if y==0x110000 else 'raw_bits'
        for n,p in ps.items():scores[doc][n][kind]-=math.log2(p)
        if y!=0x110000:nraw+=1
        if hh(h):hits['hh_events']+=1
        if h in ex:hits['adapt_block_events']+=1;applied.add(h)
        if h in mx:hits['matched_block_events']+=1
        outputs.append({'doc':doc,'h':h,'y':y,'prob':ps})
    names=['BASE','ALWAYS','ADAPT','MATCHED']
    bpc={n:math.fsum(v[n]['raw_bits'] for v in scores.values())/nraw for n in names}
    eos={n:math.fsum(v[n]['eos_bits'] for v in scores.values()) for n in names}
    gain={n:bpc[n]-bpc['ADAPT'] for n in names if n!='ADAPT'}
    passed=gain['BASE']>=.01 and gain['ALWAYS']>=.01 and gain['MATCHED']>=.005
    result={'status':'LIMITED_SIGNAL_COMPONENT' if passed else 'NO_GAIN_IN_SCOPE','raw_bpc':bpc,'eos_bits':eos,
      'gains_adapt':gain,'raw_characters':nraw,'events_with_eos':len(outputs),'beta':BETAS[bi],'field':d,
      'exceptions':len(ex),'matched_exceptions':len(mx),'test_unique_applied_exceptions':len(applied),
      'test_hits':dict(hits),'stage2_percent':83,'fresh_external_test':False}
    dump('TEST_PROBABILITIES.json',outputs);dump('DOCUMENT_SCORES.json',scores);dump('RESULT.json',result)
    print(json.dumps(result))
if __name__=='__main__':main()
