import hashlib,json,math,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
from glim_encoder import encode_syllable
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def digest(seed,value):return hashlib.sha256((seed+value).encode()).hexdigest()
def key(h):return f'{h[0]},{h[1]}'
def partition(h):return int(digest('relation-context-98202|',key(h))[:16],16)%2
def tabulate(rs):
    triples=Counter();sources=defaultdict(set)
    for r in rs:
        seq=[-2,-1,*map(ord,r['text']),0x110000]
        for a,b,c in zip(seq,seq[1:],seq[2:]):triples[a,b,c]+=1;sources[a,b,c].add(r['document_id'])
    two=defaultdict(Counter);one=defaultdict(Counter);docs=defaultdict(set)
    for (a,b,c),n in triples.items():two[a,b][c]=n;one[b][c]+=n;docs[a,b].update(sources[a,b,c])
    lab={};reliable=set()
    for h,counts in two.items():
        n=sum(counts.values())
        if min(h)<0xac00 or max(h)>0xd7a3 or n<4 or len(docs[h])<2:continue
        reliable.add(h);candidates=[]
        for y,c in counts.items():
            if c<2 or len(sources[h[0],h[1],y])<2:continue
            local=Fraction(c,1)+Fraction(1,2);local/=n+1
            background=Fraction(one[h[1]][y]-c,1)+Fraction(1,2);background/=sum(one[h[1]].values())-n+1
            if local>=2*background:candidates.append((local/background,c,y))
        if candidates:lab[h]=sorted(candidates,key=lambda x:(-x[0],-x[1],x[2]))[0][2]
    return two,lab,reliable
def main():
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    start=load('START.json');lock=load('MODEL_LOCK.json');r=load('RESULT.json')
    for p,h in start['protected'].items():assert sha(Path(p))==h
    for p,h in start['code'].items():assert sha(HERE/p)==h
    assert sha(HERE/'CONTRACT.md')==start['contract']
    rs=[json.loads(s) for s in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
    ids=sorted({x['document_id'] for x in rs},key=lambda d:digest('relation-doc-98201|',d))
    assert ids[:26]==lock['discovery_documents'] and ids[26:]==lock['confirmation_documents']
    d=[x for x in rs if x['document_id'] in set(ids[:26])];v=[x for x in rs if x['document_id'] in set(ids[26:])]
    td,ld,ed=tabulate(d);tv,lv,ev=tabulate(v)
    assert {key(h):y for h,y in ld.items()}==lock['all_discovery_labels']
    by=defaultdict(list)
    for h,y in ld.items():
        if partition(h)==0:by[y].append(h)
    fam=sorted([y for y,hs in by.items() if len(hs)>=6 and len({b for a,b in hs})>=3],key=lambda y:(-len(by[y]),y))[:16]
    assert fam==lock['families']
    hs=sorted(h for y in fam for h in by[y]);assert {key(h):ld[h] for h in hs}==lock['train_labels']
    wrong={};strata=defaultdict(list)
    for h in ld:
        if partition(h)==0:strata[h[1],int(math.log2(sum(td[h].values())))].append(h)
    for xs in strata.values():
        xs.sort(key=lambda h:digest('relation-label-98203|',key(h)));wrong.update(zip(xs,xs[1:]+xs[:1]))
    assert {key(h):list(wrong[h]) for h in hs}==lock['wrong_context']
    repeated=[{'h':list(h),'expected':ld[h],'observed':lv.get(h),'control':ld[wrong[h]],'control_h':list(wrong[h])} for h in hs if h in ev]
    assert repeated==load('REPEAT.json')
    n=len(repeated);hits=sum(x['observed']==x['expected'] for x in repeated);control=sum(x['observed']==x['control'] for x in repeated)
    bs=defaultdict(set)
    for x in repeated:
        if x['observed']==x['expected']:bs[x['expected']].add(x['h'][1])
    nf=sum(len(x)>=2 for x in bs.values());rep=r['repetition']
    assert [n,hits,control,nf]==[rep[k] for k in ['contexts','matched','control_matched','repeated_families_with_two_last_characters']]
    repstatus='LIMITED_REPEATED_RELATION' if n>=20 and hits/n>=.6 and (hits-control)/n>=.1 and nf>=3 else 'INCONCLUSIVE_SAMPLE' if n<20 else 'NO_GAIN_IN_SCOPE'
    assert repstatus==rep['status']
    # Independent role lookup and Unicode decomposition reconstruct every 58-bit code.
    lanes=[]
    for j,size in enumerate([19,21,28]):
        lane=[]
        for z in range(size):
            bits=encode_syllable(chr(0xac00+[z*588,z*28,z][j]));lane.append(int([bits[:21],bits[21:35],bits[35:]][j],2))
        lanes.append(lane)
    codes={}
    for c in range(0xac00,0xd7a4):
        z=c-0xac00;codes[c]=(lanes[0][z//588]<<37)|(lanes[1][z//28%21]<<23)|lanes[2][z%28]
        assert codes[c]==int(encode_syllable(chr(c)),2)
    freq=Counter(ord(c) for row in d for c in row['text']);groups=defaultdict(list);mapping={}
    for c in codes:groups[int(math.log2(freq[c])) if freq[c] else -1].append(c)
    for cs in groups.values():
        cs.sort(key=lambda c:digest('relation-code-98204|',str(c)));mapping.update(zip(cs,cs[1:]+cs[:1]))
    assert {str(c):v for c,v in mapping.items()}==lock['shuffle_mapping']
    shuffled={c:codes[mapping[c]] for c in codes};classcounts=Counter(ld[h] for h in hs)
    majority=sorted(classcounts,key=lambda c:(-classcounts[c],c))[0] if classcounts else None
    assert majority==lock['majority']
    checked=0;leaves={}
    def verify(node,xs,code,depth):
        nonlocal checked
        if not xs:assert node is None;return 0
        counts=Counter(ld[h] for h in xs);weights={c:Fraction(n,classcounts[c]) for c,n in counts.items()}
        pred=min(weights,key=lambda c:(-weights[c],c))
        assert node['contexts']==len(xs) and node['prediction']==pred
        def imp(ys):
            co=Counter(ld[h] for h in ys);vals=[Fraction(n,classcounts[c]) for c,n in co.items()];z=sum(vals)
            return z-sum(t*t for t in vals)/z if z else Fraction()
        best=None;value=float(imp(xs));parts={}
        if depth<3:
            for bit in range(116):
                lo=[];hi=[]
                for h in xs:
                    char=h[bit//58];lane=bit%58
                    (hi if (code[char]>>lane)&1 else lo).append(h)
                if len(lo)<4 or len(hi)<4:continue
                score=float(imp(lo)+imp(hi));checked+=1
                if score<value-1e-12:best=bit;value=score;parts[bit]=(lo,hi)
        if best is None:assert 'bit' not in node;return 1
        assert node['bit']==best
        lo,hi=parts[best]
        return verify(node['zero'],lo,code,depth+1)+verify(node['one'],hi,code,depth+1)
    for name,code in [('TRUE',codes),('SHUFFLE',shuffled)]:leaves[name]=verify(lock['trees'][name],hs,code,0)
    tesths=sorted(h for h,y in lv.items() if partition(h)==1 and y in fam)
    assert not set(hs)&set(tesths)
    target=load('PREDICTIONS.json');assert len(target)==len(tesths)
    correct=defaultdict(Counter);den=Counter(lv[h] for h in tesths)
    for h,entry in zip(tesths,target):
        assert entry['h']==list(h) and entry['label']==lv[h]
        ps={'MAJORITY':majority}
        for name,code in [('TRUE',codes),('SHUFFLE',shuffled)]:
            node=lock['trees'][name]
            while node and 'bit' in node:
                bit=node['bit'];node=node['one' if (code[h[bit//58]]>>(bit%58))&1 else 'zero']
            ps[name]=node['prediction'] if node else None
        assert ps==entry['predictions']
        for name,p in ps.items():
            if p==lv[h]:correct[name][p]+=1
    scores={}
    for name in ['TRUE','SHUFFLE','MAJORITY']:
        scores[name]=sum(correct[name][c]/den[c] for c in den)/len(den) if den else None
        acc=sum(correct[name].values())/len(tesths) if tesths else None
        assert scores[name]==r['transfer']['scores'][name]['macro_recall'] and acc==r['transfer']['scores'][name]['accuracy']
    enough=len(tesths)>=40 and len(den)>=4;passed=enough and all(scores['TRUE']-scores[x]>=.1 for x in ['SHUFFLE','MAJORITY'])
    assert r['transfer']['status']==('LIMITED_STRUCTURE_SIGNAL' if passed else 'NO_GAIN_IN_SCOPE' if enough else 'INCONCLUSIVE_SAMPLE')
    assert [len(ed),len(ld),len(ev),len(lv)]==[r[k] for k in ['discovery_reliable_contexts','discovery_preference_contexts','confirmation_reliable_contexts','confirmation_preference_contexts']]
    for p,h in start['protected'].items():assert sha(Path(p))==h
    audit={'status':'PASS_INDEPENDENT_COUNTS_LABELS_TREES_PREDICTIONS','canonical_codes_checked':11172,'tree_candidate_splits_checked':checked,
           'tree_leaves':leaves,'train_contexts':len(hs),'repeat_contexts':n,'transfer_contexts':len(tesths),'transfer_predictions_checked':3*len(tesths),
           'document_overlap':0,'rule_train_test_context_overlap':0,'protected_hashes_unchanged':True}
    (HERE/'INDEPENDENT_AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
if __name__=='__main__':main()
