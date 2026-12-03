import hashlib,json,math,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def dump(n,v):(HERE/n).write_text(json.dumps(v,ensure_ascii=False,separators=(',',':')),encoding='utf8')
def kh(h):return ','.join(map(str,h))
def hashed(seed,s):return hashlib.sha256((seed+s).encode()).digest()
def fold(h):return int.from_bytes(hashed('relation-context-98202|',kh(h))[:8],'big')%2
def events(rs):
    for r in rs:
        h=(-2,-1)
        for y in list(map(ord,r['text']))+[0x110000]:
            yield r['document_id'],h,y
            h=(h[1],y)
def stats(rs):
    two=defaultdict(Counter);one=defaultdict(Counter);docs=defaultdict(set);yd=defaultdict(set)
    for d,h,y in events(rs):
        one[h[1]][y]+=1;two[h][y]+=1;docs[h].add(d);yd[h,y].add(d)
    return two,one,docs,yd
def labels(st):
    two,one,docs,yd=st;out={};eligible=[]
    for h,row in two.items():
        n=sum(row.values())
        if not all(0xac00<=c<=0xd7a3 for c in h) or n<4 or len(docs[h])<2:continue
        eligible.append(h);bn=sum(one[h[1]].values())-n;opts=[]
        for y,c in row.items():
            if c<2 or len(yd[h,y])<2:continue
            bg=one[h[1]][y]-c
            ratio=Fraction((2*c+1)*(bn+1),(n+1)*(2*bg+1))
            if ratio>=2:opts.append((ratio,c,-y,y))
        if opts:out[h]=max(opts)[3]
    return out,set(eligible)
def buildtree(hs,lab,code,classes):
    counts=Counter(lab[h] for h in hs);weight={c:1/counts[c] for c in classes}
    words={h:code[h[0]]|(code[h[1]]<<58) for h in hs}
    def sums(xs):
        d=Counter()
        for h in xs:d[lab[h]]+=weight[lab[h]]
        return d
    def impurity(cs):
        z=sum(cs.values());return z-sum(v*v for v in cs.values())/z if z else 0.0
    def grow(xs,depth):
        cs=sums(xs);pred=min(cs,key=lambda c:(-cs[c],c));node={'prediction':pred,'contexts':len(xs)}
        if depth==3:return node
        score=impurity(cs);win=None
        for bit in range(116):
            lo=[h for h in xs if not (words[h]>>bit)&1];hi=[h for h in xs if (words[h]>>bit)&1]
            if min(len(lo),len(hi))<4:continue
            loss=impurity(sums(lo))+impurity(sums(hi))
            if loss<score-1e-12:score=loss;win=(bit,lo,hi)
        if win:
            bit,lo,hi=win;node.update(bit=bit,zero=grow(lo,depth+1),one=grow(hi,depth+1))
        return node
    return grow(hs,0) if hs else None
def predict(tree,h,code):
    if tree is None:return None
    x=code[h[0]]|(code[h[1]]<<58)
    while 'bit' in tree:tree=tree['one' if (x>>tree['bit'])&1 else 'zero']
    return tree['prediction']
def main():
    inp=ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha(inp)=='76104c285640e6a8c7f8abf9bc3674cb78b1688f4f61acffe6a7cd2ae50cdcd5'
    dump('START.json',{'protected':{str(p):sha(p) for p in [inp,ROOT/'glim_encoder.py',ROOT/'GLIM_DEFAULT_GOAL.md']},'code':{p.name:sha(p) for p in HERE.glob('*.py')},'contract':sha(HERE/'CONTRACT.md')})
    rs=[json.loads(l) for l in inp.read_text(encoding='utf8').splitlines()]
    ids=sorted({r['document_id'] for r in rs},key=lambda d:hashed('relation-doc-98201|',d));dis=set(ids[:26]);d=[r for r in rs if r['document_id'] in dis];v=[r for r in rs if r['document_id'] not in dis]
    sd=stats(d);ld,ed=labels(sd);members=defaultdict(list)
    for h,y in sorted(ld.items()):
        if fold(h)==0:members[y].append(h)
    families=sorted((y for y,hs in members.items() if len(hs)>=6 and len({h[1] for h in hs})>=3),key=lambda y:(-len(members[y]),y))[:16]
    hs=sorted(h for y in families for h in members[y]);true={c:int(encode_syllable(chr(c)),2) for c in range(0xac00,0xd7a4)}
    charcount=Counter(ord(c) for r in d for c in r['text']);bins=defaultdict(list)
    for c in true:bins[charcount[c].bit_length()-1].append(c)
    shuffled={};mapping={}
    for cs in bins.values():
        cs.sort(key=lambda c:hashed('relation-code-98204|',str(c)))
        for i,c in enumerate(cs):mapping[c]=cs[(i+1)%len(cs)];shuffled[c]=true[mapping[c]]
    trees={n:buildtree(hs,ld,code,families) for n,code in [('TRUE',true),('SHUFFLE',shuffled)]}
    counts=Counter(ld[h] for h in hs);majority=min(counts,key=lambda c:(-counts[c],c)) if counts else None
    strata=defaultdict(list);wrong={}
    for h in ld:
        if fold(h)==0:strata[h[1],sum(sd[0][h].values()).bit_length()-1].append(h)
    for xs in strata.values():
        xs.sort(key=lambda h:hashed('relation-label-98203|',kh(h)))
        for i,h in enumerate(xs):wrong[h]=xs[(i+1)%len(xs)]
    lock={'discovery_documents':ids[:26],'confirmation_documents':ids[26:],'families':families,
          'train_labels':{kh(h):ld[h] for h in hs},'all_discovery_labels':{kh(h):y for h,y in sorted(ld.items())},
          'trees':trees,'majority':majority,'shuffle_mapping':{str(c):mapping[c] for c in sorted(mapping)},
          'wrong_context':{kh(h):list(wrong[h]) for h in hs},'confirmation_labels_read':False}
    dump('MODEL_LOCK.json',lock)
    sv=stats(v);lv,ev=labels(sv)
    repeat=[]
    for h in hs:
        if h in ev:repeat.append({'h':h,'expected':ld[h],'observed':lv.get(h),'control':ld[wrong[h]],'control_h':wrong[h]})
    n=len(repeat);matched=sum(x['observed']==x['expected'] for x in repeat);cm=sum(x['observed']==x['control'] for x in repeat)
    replicated=defaultdict(list)
    for x in repeat:
        if x['observed']==x['expected']:replicated[x['expected']].append(x['h'])
    repeatedfamilies=sum(len({h[1] for h in xs})>=2 for xs in replicated.values())
    repetition={'contexts':n,'matched':matched,'control_matched':cm,'match_rate':matched/n if n else None,'control_rate':cm/n if n else None,
      'repeated_families_with_two_last_characters':repeatedfamilies,'changed_control_contexts':sum(x['h']!=x['control_h'] for x in repeat),
      'changed_control_labels':sum(x['expected']!=x['control'] for x in repeat)}
    repetition['status']='LIMITED_REPEATED_RELATION' if n>=20 and matched/n>=.6 and (matched-cm)/n>=.1 and repeatedfamilies>=3 else 'INCONCLUSIVE_SAMPLE' if n<20 else 'NO_GAIN_IN_SCOPE'
    tesths=sorted(h for h,y in lv.items() if fold(h)==1 and y in families)
    preds=[]
    for h in tesths:preds.append({'h':h,'label':lv[h],'predictions':{**{name:predict(t,h,code) for (name,t),code in zip(trees.items(),[true,shuffled])},'MAJORITY':majority}})
    totals=Counter(x['label'] for x in preds);scores={}
    for name in ['TRUE','SHUFFLE','MAJORITY']:
        hit=Counter(x['label'] for x in preds if x['predictions'][name]==x['label'])
        scores[name]={'accuracy':sum(hit.values())/len(preds) if preds else None,'macro_recall':sum(hit[c]/totals[c] for c in totals)/len(totals) if totals else None,'correct_by_class':dict(hit)}
    support=len(preds)>=40 and len(totals)>=4
    passed=support and all(scores['TRUE']['macro_recall']-scores[n]['macro_recall']>=.1 for n in ['SHUFFLE','MAJORITY'])
    transfer={'status':'LIMITED_STRUCTURE_SIGNAL' if passed else 'NO_GAIN_IN_SCOPE' if support else 'INCONCLUSIVE_SAMPLE','contexts':len(preds),'classes':len(totals),'class_counts':dict(totals),'scores':scores}
    result={'discovery_characters':sum(len(r['text']) for r in d),'confirmation_characters':sum(len(r['text']) for r in v),
      'discovery_reliable_contexts':len(ed),'discovery_preference_contexts':len(ld),'families':len(families),'training_contexts':len(hs),
      'confirmation_reliable_contexts':len(ev),'confirmation_preference_contexts':len(lv),'confirmation_fold1_preferences':sum(fold(h)==1 for h in lv),
      'repetition':repetition,'transfer':transfer,'code_permuted_characters':sum(c!=mapping[c] for c in mapping),'stage2_percent':83}
    dump('REPEAT.json',repeat);dump('PREDICTIONS.json',preds);dump('RESULT.json',result)
    print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
