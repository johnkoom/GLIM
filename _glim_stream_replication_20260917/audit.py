import hashlib,json,math,sys,copy,importlib.util,struct
from pathlib import Path
from collections import Counter,defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sig(x):
    if x<0:t=math.exp(x);return t/(1+t)
    return 1/(1+math.exp(-x))
def canonical():
    lanes=[]
    for j,size in enumerate([19,21,28]):
        vals=[]
        for k in range(size):
            s=encode_syllable(chr(0xac00+[k*588,k*28,k][j]));vals.append(int([s[:21],s[21:35],s[35:]][j],2))
        lanes.append(vals)
    return {c:(lanes[0][(c-0xac00)//588]<<37)|(lanes[1][(c-0xac00)//28%21]<<23)|lanes[2][(c-0xac00)%28] for c in range(0xac00,0xd7a4)}
class Ref:
    def __init__(self,codes):
        self.codes=codes;self.unigram=Counter();self.bigram=defaultdict(Counter);self.pair=defaultdict(Counter);self.n=0
        self.hh=Counter();self.branch={s:[Counter() for _ in range(4)] for s in codes};self.credit={s:[0.]*4 for s in codes}
    def evaluate(self,h,y,fixed=None):
        n1=sum(self.bigram.get(h[1],{}).values());n2=sum(self.pair.get(h,{}).values())
        p0=self.unigram[y]/(self.n+8)+(8/(self.n+8))/1112065
        p1=self.bigram.get(h[1],{}).get(y,0)/(n1+16)+16/(n1+16)*p0
        own=self.pair.get(h,{}).get(y,0)/(n2+64);scale=64/(n2+64);base=own+scale*p1
        out={'BASE':base,'FIXED_CREDIT':base};updates={}
        for name,code in self.codes.items():
            if min(h)<0xac00 or max(h)>0xd7a3:out[name]=base;continue
            idx=int(bool(code[h[0]]&(1<<10)))*2+int(bool(code[h[1]]&(1<<15)))
            nh=sum(self.hh.values());prior=self.hh[y]/(nh+32)+32/(nh+32)*p0
            co=self.branch[name][idx];nr=sum(co.values());rel=co[y]/(nr+32)+32/(nr+32)*prior
            q=own+scale*(.75*p1+.25*rel);weight=sig(self.credit[name][idx]);out[name]=base+weight*(q-base);updates[name]=(idx,q)
            if name=='TRUE' and fixed is not None:out['FIXED_CREDIT']=base+sig(fixed[idx])*(q-base)
        return out,updates
    def observe(self,h,y,out,updates):
        for name,(idx,q) in updates.items():self.credit[name][idx]+=math.log(q)-math.log(out['BASE']);self.branch[name][idx][y]+=1
        if updates:self.hh[y]+=1
        self.unigram[y]+=1;self.bigram[h[1]][y]+=1;self.pair[h][y]+=1;self.n+=1
    def check(self,target):
        convert=lambda c:{str(k):v for k,v in c.items()}
        assert convert(self.unigram)==target['global'] and convert(self.hh)==target['hh'] and self.n==target['events']
        assert {str(k):convert(v) for k,v in self.bigram.items()}==target['one']
        assert {f'{h[0]},{h[1]}':convert(v) for h,v in self.pair.items()}==target['two']
        assert {n:[convert(v) for v in cs] for n,cs in self.branch.items()}==target['groups']
        return max(abs(v-target['odds'][n][i]) for n,vs in self.credit.items() for i,v in enumerate(vs))
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();start=load('START.json');lock=load('MODEL_LOCK.json');result=load('RESULT.json')
    for p,h in start['protected'].items():assert sha(Path(p))==h
    for p,h in start['code'].items():assert sha(HERE/p)==h
    assert sha(HERE/'CONTRACT.md')==start['contract']
    manifest=load('MANIFEST.json')
    assert sha(HERE/'MANIFEST.json')==start['manifest_sha256']
    assert sha(HERE/'CONTRACT.md')==manifest['contract_sha256']
    assert sha(HERE/'TEST.jsonl')==manifest['test_sha256']
    assert sha(HERE/'FIT.jsonl')==manifest['fit_sha256']
    oldids=set();oldtext=set()
    for p,h in manifest['prior_input_hashes'].items():
        assert sha(Path(p))==h
        for line in Path(p).read_text(encoding='utf8').splitlines():
            row=json.loads(line);oldids.add(row['document_id'])
            if row['text'].strip():oldtext.add(row['text'])
    for p,h in manifest['protected'].items():assert sha(Path(p))==h
    test=[json.loads(line) for line in (HERE/'TEST.jsonl').read_text(encoding='utf8').splitlines()]
    assert not {x['document_id'] for x in test}&oldids
    assert not {x['text'] for x in test if x['text'].strip()}&oldtext
    grouped=defaultdict(list)
    for row in test:grouped[row['document_id']].append(row['text'])
    assert list(grouped)==[d['id'] for d in manifest['test_documents']]
    for d in manifest['test_documents']:
        digest=hashlib.sha256()
        for txt in grouped[d['id']]:
            data=txt.encode('utf8');digest.update(struct.pack('<Q',len(data)));digest.update(data)
        assert digest.hexdigest()==d['content_sha256']
        assert int(hashlib.sha256(('stream-replication-98401:'+digest.hexdigest()).encode()).hexdigest(),16)%5==0
    true=canonical();order=sorted(true,key=lambda c:hashlib.sha256(f'stream-code-98302|{c}'.encode()).hexdigest());shuf=dict(zip(order,[true[c] for c in order[1:]+order[:1]]));codes={'TRUE':true,'SHUFFLE':shuf}
    assert {str(c):v for c,v in true.items()}==lock['true_codes'] and {str(c):v for c,v in shuf.items()}==lock['shuffle_codes']
    # Every serial prefix before bit 58 is decoder-only, and every full frame roundtrips.
    decode={v:c for c,v in true.items()};prefixes=0
    for c,word in true.items():
        current=0;emitted=[]
        for i,bit in enumerate(encode_syllable(chr(c)),1):
            current=2*current+int(bit)
            if i==58:emitted.append(decode[current])
            else:assert not emitted;prefixes+=1
        assert emitted==[c] and current==word
    rows=[json.loads(s) for s in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
    ids=sorted({r['document_id'] for r in rows},key=lambda d:hashlib.sha256(('stream-doc-98301|'+d).encode()).hexdigest());rank={d:i for i,d in enumerate(ids)};rows.sort(key=lambda r:rank[r['document_id']])
    assert ids[:26]==lock['warm_documents'] and [d['id'] for d in manifest['test_documents']]==lock['evaluation_documents']
    def stream(rs):
        for r in rs:
            seq=[-2,-1,*map(ord,r['text']),0x110000]
            for a,b,y in zip(seq,seq[1:],seq[2:]):yield r['document_id'],(a,b),y
    ref=Ref(codes)
    for doc,h,y in stream([r for r in rows if rank[r['document_id']]<26]):
        out,up=ref.evaluate(h,y);ref.observe(h,y,out,up)
    odds_error=ref.check(load('WARM_STATE.json'));fixed=ref.credit['TRUE'][:];frozen=copy.deepcopy(ref)
    output=load('PREDICTIONS.json');score=defaultdict(lambda:defaultdict(lambda:Counter()));maxprob=0;num=0
    for entry,(doc,h,y) in zip(output,stream(test)):
        assert [doc,list(h),y,ref.n]==[entry['doc'],entry['h'],entry['y'],entry['prior_events']]
        out,up=ref.evaluate(h,y,fixed);f,_=frozen.evaluate(h,y)
        ps={'BASE_LIVE':out['BASE'],'BASE_FROZEN':f['BASE'],'TRUE_LIVE':out['TRUE'],'TRUE_FROZEN':f['TRUE'],'SHUFFLE_LIVE':out['SHUFFLE'],'TRUE_FIXED_CREDIT':out['FIXED_CREDIT']}
        for n,p in ps.items():maxprob=max(maxprob,abs(p-entry['probabilities'][n]));score[doc][n]['eos' if y==0x110000 else 'raw']-=math.log2(p)
        ref.observe(h,y,out,up);num+=1
    assert num==len(output)==result['evaluation_events']==sum(len(r['text'])+1 for r in test)
    odds_error=max(odds_error,ref.check(load('FINAL_STATE.json')));frozen.check(load('WARM_STATE.json'))
    target=load('DOCUMENT_SCORES.json');maxscore=max(abs(v-target[d][n][k]) for d,arms in score.items() for n,vs in arms.items() for k,v in vs.items())
    assert maxprob<1e-12 and odds_error<1e-8 and maxscore<1e-7
    for n in result['bpc']:
        assert abs(sum(v[n]['raw'] for v in score.values())/result['raw_characters']-result['bpc'][n])<1e-10
    b=result['bpc'];assert result['flow_learning_signal']==(b['TRUE_FROZEN']-b['TRUE_LIVE']>=.01)
    assert result['bit_additional_signal']==(b['BASE_LIVE']-b['TRUE_LIVE']>=.01 and b['SHUFFLE_LIVE']-b['TRUE_LIVE']>=.01)
    assert result['credit_additional_signal']==(b['TRUE_FIXED_CREDIT']-b['TRUE_LIVE']>=.005)
    # Primary implementation causality smoke: same prefix, changed future suffix.
    spec=importlib.util.spec_from_file_location('primary_smoke',HERE/'run.py');primary=importlib.util.module_from_spec(spec);spec.loader.exec_module(primary)
    def trace(text):
        s=primary.State();values=[]
        for _,h,y in primary.events([{'document_id':'smoke','text':text}]):
            ps,up=s.read(h,y,codes);values.append(ps);s.write(h,y,ps,up)
        return values
    prefix='한글비트가흐르면';assert trace(prefix+'가나다')[:len(prefix)]==trace(prefix+'마바사')[:len(prefix)]
    for p,h in start['protected'].items():assert sha(Path(p))==h
    assert sha(HERE/'WARM_STATE.json')==sha(ROOT/'_glim_stream_learning_20260917/WARM_STATE.json')
    for p,h in manifest['protected'].items():assert sha(Path(p))==h
    audit={'new_document_overlap':0,'new_paragraph_overlap':0,'warm_state_equal_original':True,'status':'PASS_INDEPENDENT_PREQUENTIAL_REPLAY','probabilities_checked':num*6,'max_probability_error':maxprob,'max_credit_error':odds_error,
          'max_document_bits_error':maxscore,'warm_and_final_states_checked':True,'decoder_codes_checked':11172,'decoder_partial_prefixes_checked':prefixes,
          'future_suffix_prefix_invariance':True,'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
if __name__=='__main__':main()
