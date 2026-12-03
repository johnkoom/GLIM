"""Positive-trace deterministic state merging, with legal GLIM bit frames."""
import hashlib,json,math,random,time
from collections import Counter,defaultdict,deque
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parent
EOS=0x110000;SEED=20261008143;ALPHA=.05;SUPPORT=32;PAIR_CAP=500000;NODE_CAP=100000
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    payload=(json.dumps(value,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf-8')
    assert len(payload)+sum(v.stat().st_size for v in H.iterdir() if v.is_file())<=64*1024**2,'FOLDER_BYTE_CAP'
    p.write_bytes(payload)
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def data():
    rng=random.Random(SEED);training=[];lengths=[]
    for source,end in [('가','라'),('나','마')]:
        for i in range(1024):
            k=1
            while rng.random()>=.25:k+=1
            lengths.append(k);training.append([ord(source)]+[ord('다')]*k+[ord(end),EOS])
    return training,max(lengths)
def test_data(M):
    testing=[]
    for k in [M+1,M+3,M+7,M+15]:
        for source,end in [('가','라'),('나','마')]:
            testing.extend([[ord(source)]+[ord('다')]*k+[ord(end),EOS] for _ in range(64)])
    return testing
def fields(book,representation):
    if representation=='TRUE':return [[format(v,'021b') for v in book['cho_values']],
      [format(v,'014b') for v in book['jung_values']],[format(v,'023b') for v in book['jong_values']]]
    return [[format(v,'05b') for v in range(n)] for n in (19,21,28)]
def frame(value,strings):
    if value==EOS:return '1'
    i=value-44032;return '0'+strings[0][i//588]+strings[1][(i//28)%21]+strings[2][i%28]
def grammar(strings):
    nodes=[None];intern={};cache={}
    def make(field,prefix):
        key=(field,prefix)
        if key in cache:return cache[key]
        candidates=[v for v in strings[field] if v.startswith(prefix)]
        assert candidates
        children=[];counts=[]
        for bit in '01':
            subset=[v for v in candidates if v.startswith(prefix+bit)];counts.append(len(subset))
            if not subset:children.append(-1)
            elif len(prefix)+1==len(candidates[0]):children.append(make(field+1,'') if field<2 else 0)
            else:children.append(make(field,prefix+bit))
        signature=(field,len(prefix),tuple(children),tuple(counts))
        if signature not in intern:
            intern[signature]=len(nodes);nodes.append({'field':field,'prefix':prefix,'child':children,'prob':[n/len(candidates) for n in counts]})
        result=intern[signature];cache[key]=result;return result
    root=make(0,'');nodes[0]={'field':-1,'prefix':'','child':[root,0],'prob':[11172/11173,1/11173]}
    return nodes
def pta(training,strings,G):
    children=[[-1,-1]];counts=[[0,0]];g=[0];parent=[-1];incoming=[-1];boundaries=[0];future={}
    width=len(frame(44032,strings))+1
    for trace in training:
        q=0
        for j,value in enumerate(trace):
            boundary=q
            boundaries[q]=q
            if boundary not in future:future[boundary]=[[0]*width for _ in range(4)]+[0]*4
            for hi,horizon in enumerate((1,2,4,8)):
                target=j+horizon-1
                if target<len(trace):
                    v=trace[target];vector=([0]*(width-1)+[1]) if v==EOS else ([int(b) for b in frame(v,strings)]+[0])
                    for k,x in enumerate(vector):future[boundary][hi][k]+=x
                    future[boundary][4+hi]+=1
            for b in frame(value,strings):
                bit=int(b);counts[q][bit]+=1
                if children[q][bit]<0:
                    assert len(g)<NODE_CAP,'NODE_CAP'
                    child=len(g);children[q][bit]=child
                    children.append([-1,-1]);counts.append([0,0]);g.append(G[g[q]]['child'][bit]);assert g[-1]>=0
                    parent.append(q);incoming.append(bit);boundaries.append(boundary)
                q=children[q][bit]
    return {'children':children,'counts':counts,'g':g,'parent':parent,'incoming':incoming,'boundary':boundaries,'future':future}
def signatures(P):
    result={}
    for q,values in P['future'].items():
        s=[]
        for j in range(4):
            n=values[4+j]
            s.extend([-1]*len(values[j]) if not n else [0 if 4*x<=n else 2 if 4*x>=3*n else 1 for x in values[j]])
        result[q]=tuple(s)
    return result
def lookup_model(P):
    labels=signatures(P);groups={};membership=[]
    for q,g in enumerate(P['g']):
        key=(g,labels[P['boundary'][q]]);index=groups.setdefault(key,len(groups));membership.append(index)
    hist=[[0,0] for _ in groups]
    for q,i in enumerate(membership):
        for b in (0,1):hist[i][b]+=P['counts'][q][b]
    return {'member':membership,'counts':hist,'groups':len(groups)}
def merge_model(P,G,pair_cap=PAIR_CAP):
    parent=list(range(len(P['g'])));children=[v.copy() for v in P['children']];counts=[v.copy() for v in P['counts']]
    operations=attempts=accepted=rejected=low_checks=rollback_checks=rollback_attempts=0
    rank=[0]*len(parent);pending=deque([0]);ordinal=0
    while pending:
        q=pending.popleft();rank[q]=ordinal;ordinal+=1
        pending.extend(v for v in P['children'][q] if v>=0)
    order=lambda q:rank[q]
    def find(a):
        while parent[a]!=a:a=parent[a]
        return a
    def attempt(left,right):
        nonlocal operations,low_checks,rollback_checks,rollback_attempts
        changes=[];original={};todo=[(left,right)]
        while todo:
            a,b=map(find,todo.pop())
            if a==b:continue
            operations+=1;assert operations<=pair_cap,'PAIR_CAP'
            valid=P['g'][a]==P['g'][b]
            na,nb=sum(counts[a]),sum(counts[b])
            stochastic=min(G[P['g'][a]]['prob'])>0
            if valid and stochastic and na>=SUPPORT and nb>=SUPPORT:
                bound=math.sqrt(math.log(2/ALPHA)/(2*na))+math.sqrt(math.log(2/ALPHA)/(2*nb))
                valid=all(abs(counts[a][k]/na-counts[b][k]/nb)<=bound for k in (0,1))
            elif valid and stochastic:low_checks+=1
            if not valid:
                for kind,index,old in reversed(changes):
                    if kind=='p':parent[index]=old
                    elif kind=='c':counts[index]=old
                    else:children[index]=old
                for (kind,index),old in original.items():
                    current=parent[index] if kind=='p' else counts[index] if kind=='c' else children[index]
                    assert current==old,'ROLLBACK_VALUE_MISMATCH';rollback_checks+=1
                rollback_attempts+=1
                return False
            delta=[('p',b,parent[b]),('c',a,counts[a].copy()),('e',a,children[a].copy())]
            for kind,index,old in delta:original.setdefault((kind,index),old)
            changes.extend(delta)
            parent[b]=a;counts[a]=[counts[a][k]+counts[b][k] for k in (0,1)]
            for bit in (0,1):
                u,v=children[a][bit],children[b][bit]
                if u<0:children[a][bit]=v
                elif v>=0:todo.append((u,v))
        return True
    red=[0]
    while True:
        red=sorted(set(find(a) for a in red),key=order);rs=set(red);blue=[]
        for a in red:
            for b in children[a]:
                if b>=0 and find(b) not in rs:blue.append(find(b))
        if not blue:break
        b=min(set(blue),key=order);merged=False
        for a in red:
            if P['g'][a]!=P['g'][b]:continue
            if min(G[P['g'][a]]['prob'])>0 and min(sum(counts[a]),sum(counts[b]))<SUPPORT:continue
            attempts+=1
            if attempt(a,b):accepted+=1;merged=True;break
            rejected+=1
        if not merged:red.append(b)
    members=[find(a) for a in range(len(parent))];roots=sorted(set(members));idx={q:i for i,q in enumerate(roots)}
    model={'member':[idx[a] for a in members],'root':idx[find(0)],'g':[P['g'][q] for q in roots],
      'counts':[counts[q] for q in roots],'children':[[idx[find(v)] if v>=0 else -1 for v in children[q]] for q in roots],
      'operations':operations,'attempts':attempts,'accepted':accepted,'rejected':rejected,'low_support_checks':low_checks}
    model.update(rollback_value_checks=rollback_checks,rollback_verified_attempts=rollback_attempts)
    assert rollback_attempts==rejected
    for q in range(len(P['g'])):
        for b,v in enumerate(P['children'][q]):
            if v>=0:assert model['children'][model['member'][q]][b]==model['member'][v]
    assert [sum(v[b] for v in model['counts']) for b in (0,1)]==[sum(v[b] for v in P['counts']) for b in (0,1)]
    return model
def fallback(P,G):
    out=[[0,0] for _ in G]
    for q,g in enumerate(P['g']):
        for bit in (0,1):out[g][bit]+=P['counts'][q][bit]
    return out
def step_probability(hist,G,g,bit):return (hist[bit]+G[g]['prob'][bit])/(sum(hist)+1)
def evaluate(traces,strings,G,P,M,L,F):
    bit_results=[];missing=[0,0,0];symbol_records=[]
    for trace in traces:
        state=M['root'];lookup=0
        for pos,value in enumerate(trace):
            reset=M['root'];loss=[0.,0.,0.]
            for character in frame(value,strings):
                b=int(character)
                for arm in (0,2):
                    s=state if arm==0 else reset
                    gg=M['g'][s] if s>=0 else (-s-1)
                    hist=M['counts'][s] if s>=0 else F[gg]
                    prob=step_probability(hist,G,gg,b);assert 0<prob<=1
                    loss[arm]-=math.log2(prob)
                    dest=M['children'][s][b] if s>=0 else -1
                    if dest<0:dest=-G[gg]['child'][b]-1;missing[arm]+=1
                    if arm==0:state=dest
                    else:reset=dest
                if lookup>=0:
                    gg=P['g'][lookup];hist=L['counts'][L['member'][lookup]]
                    dest=P['children'][lookup][b]
                else:gg=-lookup-1;hist=F[gg];dest=-1
                prob=step_probability(hist,G,gg,b);assert 0<prob<=1
                loss[1]-=math.log2(prob)
                if dest<0:dest=-G[gg]['child'][b]-1;missing[1]+=1
                lookup=dest
            bit_results.append(loss);symbol_records.append([len(trace)-3,pos,value])
    return bit_results,symbol_records,missing
