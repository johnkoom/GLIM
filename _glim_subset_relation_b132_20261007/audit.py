"""Independent Unicode count rebuild and rectangle probability replay."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import hashlib,importlib.util,json,math,time
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;OLD=ROOT/'_glim_parent_excluded_credit_b128_20261007'
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
verify();tick=time.perf_counter();assert not (H/'AUDIT.json').exists()
sp=importlib.util.spec_from_file_location('b132_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b132_encoder_check',ROOT/'glim_encoder.py')
enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json');perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec['native58']
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
PATHS=[('PART','TRUE'),('WHOLE','TRUE'),('PART','SHUFFLE'),('PART','JAMO')];ALLC=(1<<19)-1
with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
    docs={d:list(map(int,z['y'][z['doc']==d])) for d in A+B}
def records(ids):
    out=[]
    for d in sorted(ids):
        two=[];s=(ref.START,ref.START,'',())
        for pos,y in enumerate(docs[d]):
            out.append((d,pos,y,tuple(two),s,not bool(s[2])))
            if ref.han(y):two=(two+[y])[-2:]
            s=ref.advance(s,y)
    return out
def sources(rows,kind):
    return np.array([-1 if len(r[3])<2 else ((perm[r[3][-1]-0xac00] if kind=='SHUFFLE' else r[3][-1]-0xac00)%28) for r in rows],dtype=np.int64)
def members(mask,size):return [i for i in range(size) if mask&(1<<i)]
def rebuild_bank(words,width,all_allowed):
    groups={}
    options=[[]]+[[[p,v]] for p in range(width) for v in range(2)]
    for desc in options:
        chosen=[i for i,w in enumerate(words) if all((w//(2**p))%2==v for p,v in desc)]
        if len(chosen)<2 or not all_allowed and len(chosen)==len(words):continue
        m=sum(2**i for i in chosen)
        if m not in groups or (len(desc),desc)<(len(groups[m]),groups[m]):groups[m]=desc
    return {str(m):groups[m] for m in sorted(groups)}
BANK=load(H/'BANK.json');assert rebuild_bank(codec['jong_values'],23,True)==BANK['G']
assert rebuild_bank(codec['cho_values'],21,False)==BANK['S'] and BANK['all_paths_candidates']==3315
inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def word(key):return ''.join(inverse[v] if t=='G' else chr(v) for t,v in key)
def rebuild_parent(ids,path):
    raw={name:defaultdict(Counter) for name,tau in ref.LAYERS}
    for doc in sorted(ids):
        state=(ref.START,ref.START,'',())
        for y in docs[doc]:
            for name,tau in ref.LAYERS:
                if name in ('u','RECENT') and not ref.enabled(state):continue
                raw[name][ref.key(state,name)][y]+=1
            state=ref.advance(state,y)
    frozen=load(path)
    for name,tau in ref.LAYERS:
        decoded={}
        for key,counts,N in frozen[name]:
            logical=tuple(key) if name in ('U','c1','c2') else word(key) if name=='u' else tuple(word(w) for w in key)
            assert logical not in decoded and sum(n for y,n in counts)==N
            decoded[logical]=dict(counts)
        assert decoded=={k:dict(v) for k,v in raw[name].items()},(path,name)
    del frozen
    out={}
    for name,groups in raw.items():
        out[name]={}
        for key,hist in groups.items():
            hh={y:n for y,n in hist.items() if ref.han(y)};_,nh,C,CV=ref.stats(hh)
            out[name][key]=(dict(hist),sum(hist.values()),nh,C,CV)
    return out,sum(len(g) for g in raw.values())
def priorC(rows,parent):
    # Reverse expansion of the count recursion, not the production forward loop.
    out=np.empty((len(rows),19));cache={}
    for i,row in enumerate(rows):
        s=row[4];layers=[(name,tau,ref.key(s,name)) for name,tau in ref.LAYERS if name not in ('u','RECENT') or ref.enabled(s)]
        key=tuple(layers)
        if key not in cache:
            sums=np.zeros(19);han=0.;weight=1.
            for name,tau,k in reversed(layers):
                hist,N,Hh,C,CV=parent[name].get(k,({},0,0,{},{}))
                sums+=weight*np.array([C.get(c,0) for c in range(19)])/(N+tau)
                han+=weight*Hh/(N+tau);weight*=tau/(N+tau)
            sums+=588*ref.U*weight;han+=11172*ref.U*weight
            cache[key]=sums/han
        out[i]=cache[key]
    assert np.max(np.abs(out.sum(axis=1)-1))<1e-12 and np.all(out>0)
    return out
def book(rows,kind):
    ids=sorted({r[0] for r in rows});by={d:[Counter() for _ in range(28)] for d in ids};glyph={d:Counter() for d in ids}
    for r,s in zip(rows,sources(rows,kind)):
        if len(r[3])==2 and ref.han(r[2]):by[r[0]][int(s)][(r[2]-0xac00)//588]+=1;glyph[r[0]][r[2]]+=1
    return by,glyph
def count_array(by):return np.array([[[counts.get(c,0) for c in range(19)] for counts in by[d]] for d in sorted(by)],dtype=np.int64)
def preparation(rows,kind,base,prior,by,glyph,loo=False):
    ids=sorted({r[0] for r in rows});active=np.array([i for i,r in enumerate(rows) if len(r[3])==2 and ref.han(r[2])],dtype=np.int64)
    selected=[rows[i] for i in active];src=sources(selected,kind);c=np.array([(r[2]-0xac00)//588 for r in selected],dtype=np.int64)
    doc=np.array([ids.index(r[0]) for r in selected],dtype=np.int64);bb=base[active];pc=prior[active];views=[];pools=[]
    for held in ids if loo else [None]:
        fit=[d for d in sorted(by) if not loo or d!=held]
        counts=[sum((by[d][s] for d in fit),Counter()) for s in range(28)]
        views.append([[v.get(k,0) for k in range(19)] for v in counts]);pools.append(ref.stats(sum((glyph[d] for d in fit),Counter())))
    view=np.array(views,dtype=np.int64);vd=doc if loo else np.zeros(len(selected),dtype=np.int64)
    parts=np.array([ref.conditional(pools[int(k)],r[2],tuple(b))[1] for k,r,b in zip(vd,selected,bb)]).reshape(-1,3)
    n=view.sum(axis=2)[vd,src];num=view[vd,src,c];pr=bb[:,2]/bb[:,1]
    assert np.max(np.abs(pr-pc[np.arange(len(c)),c]))<1e-12
    sep=(num+64*pr)/(n+64);sep[n==0]=parts[n==0,0]
    q=(bb[:,0]+bb[:,1]*sep*parts[:,1]*parts[:,2])/2
    out={'src':src,'c':c,'doc':doc,'docs':ids,'idx':active,'base':bb,'view':view,'vd':vd,'n':n,'num':num,
        'prior':pr,'priorC':pc,'tail':parts[:,1]*parts[:,2],'sep_pc':sep,'sep_q':q,'group':{},'subset':{},'input':{}}
    for gm in map(int,BANK['G']):
        out['group'][gm]=view[:,members(gm,28)].sum(axis=1);out['input'][gm]=np.isin(src,members(gm,28))
    for sm in list(map(int,BANK['S']))+[ALLC]:
        rr=pc[:,members(sm,19)].sum(axis=1) if sm!=ALLC else np.ones(len(c))
        nn=view[vd,src][:,members(sm,19)].sum(axis=1)
        out['subset'][sm]=(rr,nn,np.isin(c,members(sm,19)))
    return out
def indices(d,node):return np.flatnonzero(d['input'][node[0]]&d['subset'][node[1]][2])
def qblock(d,node,ix):
    gm,sm=node;cnt=d['group'][gm];v=d['vd'][ix]
    den=cnt[:,members(sm,19)].sum(axis=1)[v];num=cnt[v,d['c'][ix]]
    rS,nS,inside=d['subset'][sm];rS=rS[ix];nS=nS[ix]
    pc=(nS+64*rS)*(num+64*d['prior'][ix])/((d['n'][ix]+64)*(den+64*rS))
    empty=(d['n'][ix]==0)|(den==0);pc[empty]=d['sep_pc'][ix][empty]
    return (d['base'][ix,0]+d['base'][ix,1]*pc*d['tail'][ix])/2
def conflict(a,b):return bool(set(members(a[0],28))&set(members(b[0],28)) and set(members(a[1],19))&set(members(b[1],19)))
def qprogram(d,nodes):
    out=d['sep_q'].copy()
    for j,n in enumerate(nodes):
        assert all(not conflict(n,m) for m in nodes[:j]);ix=indices(d,n);out[ix]=qblock(d,n,ix)
    return out
def replay(d,mode):
    ev=[]
    for gm in map(int,BANK['G']):
        for sm in ([ALLC] if mode=='WHOLE' else map(int,BANK['S'])):
            node=[gm,sm];ix=indices(d,node);gain=math.fsum(map(float,np.log2(qblock(d,node,ix)/d['sep_q'][ix])))
            ev.append({'node':node,'events':len(ix),'raw_gain_bits':gain})
    chosen=[];states=[{'nodes':[],'gain_bits':0.}]
    for row in sorted(ev,key=lambda r:(-round(r['raw_gain_bits'],7),r['node'])):
        if round(row['raw_gain_bits'],7)<=0:break
        if any(conflict(row['node'],n) for n in chosen):continue
        chosen.append(row['node']);gain=math.fsum(map(float,np.log2(qprogram(d,chosen)/d['sep_q'])))
        states.append({'nodes':[n[:] for n in chosen],'gain_bits':gain})
        if len(chosen)==4:break
    return {'mode':mode,'evaluations':ev,'states':states,'candidate_count':len(ev)}
def equal(expected,actual):
    if isinstance(expected,dict):
        assert expected.keys()==actual.keys()
        for k in expected:equal(expected[k],actual[k])
    elif isinstance(expected,list):
        assert len(expected)==len(actual)
        for x,y in zip(expected,actual):equal(x,y)
    elif isinstance(expected,float):assert abs(expected-actual)<1e-7,(expected,actual)
    else:assert expected==actual,(expected,actual)
def body(node):return 4+6*(len(BANK['G'][str(node[0])])+len([] if node[1]==ALLC else BANK['S'][str(node[1])]))
def description(nodes):return 5+sum(body(n) for n in nodes) if nodes else 0
def confirmation(g,c,birth):
    nodes=sorted({tuple(n) for state in birth['states'] for n in state['nodes']});records=[];book={}
    for node in nodes:
        gi=indices(g,node);ci=indices(c,node);gain=np.log2(qblock(c,node,ci)/c['sep_q'][ci])
        db=[math.fsum(float(v) for v,doc in zip(gain,c['doc'][ci]) if doc==i) for i in range(len(c['docs']))]
        total=math.fsum(map(float,gain));penalty=body(node)+math.log2(birth['candidate_count']+1);reasons=[]
        if len(gi)<16:reasons.append('PROP_RECTANGLE_SUPPORT')
        if len(ci)<16:reasons.append('CONF_RECTANGLE_SUPPORT')
        if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
        if sum(v>0 for v in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        record={'node':list(node),'support_propose':len(gi),'support_confirm':len(ci),'gain_bits':total,'doc_gain_bits':db,
            'body_bits':body(node),'penalty_bits':penalty,'accepted':not reasons,'rejection_reasons':reasons}
        records.append(record);book[node]=record
    paths=[]
    for state in birth['states']:
        accepted=[book[tuple(n)] for n in state['nodes'] if book[tuple(n)]['accepted']];selected=[r['node'] for r in accepted]
        gain=math.fsum(r['gain_bits'] for r in accepted);db=[math.fsum(r['doc_gain_bits'][i] for r in accepted) for i in range(len(c['docs']))]
        penalty=description(selected)+math.log2(len(birth['states'])+1);reasons=[]
        if not selected:reasons.append('NONE')
        if selected and gain<=penalty:reasons.append('GAIN_BELOW_PENALTY')
        if selected and sum(v>0 for v in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        paths.append({'proposed_nodes':state['nodes'],'nodes':selected,'gain_bits':gain,'doc_gain_bits':db,'description_bits':description(selected),
            'penalty_bits':penalty,'score':gain-penalty,'accepted':not reasons,'rejection_reasons':reasons})
    good=[p for p in paths if p['accepted']];selected=min(good,key=lambda p:(-round(p['score'],7),p['nodes']))['nodes'] if good else []
    return selected,{'node_bank':records,'path_bank':paths,'node_count':len(nodes),'path_count':len(paths)}
def decode(blob):
    bits=''.join(format(v,'08b')[::-1] for v in blob);cursor=0
    def take(n):
        nonlocal cursor
        s=bits[cursor:cursor+n];assert len(s)==n;cursor+=n;return int(s[::-1],2)
    assert take(2)==0;k=take(3);assert k<=4;nodes=[]
    for j in range(k):
        node=[]
        for words,width,key in ((codec['jong_values'],23,'G'),(codec['cho_values'],21,'S')):
            length=take(2);assert length<=1;desc=[]
            for _ in range(length):
                pos=take(5);value=take(1);assert pos<width;desc.append([pos,value])
            mask=sum(2**i for i,w in enumerate(words) if all(w//2**p%2==v for p,v in desc))
            assert desc==([] if key=='S' and mask==ALLC else BANK[key][str(mask)])
            node.append(mask)
        assert all(not conflict(node,n) for n in nodes);nodes.append(node)
    assert len(blob)==math.ceil(cursor/8) and not any(x=='1' for x in bits[cursor:])
    assert cursor==(description(nodes) if nodes else 5)
    return nodes
g=records(PROP);c=records(CONF);a=records(A);b=records(B)
with np.load(OLD/'CREDIT_PRIORS.npz') as z:gb=z['excluded'];cb=z['confirm']
gpc=np.empty((len(g),19));parentcells=0;parentschecked=0;parentmax=0.
for held in PROP:
    par,cells=rebuild_parent([d for d in PROP if d!=held],OLD/('PARENT_EXCLUDE_'+str(held)+'.json'))
    ix=[i for i,r in enumerate(g) if r[0]==held];rows=[g[i] for i in ix];bb=np.array([ref.prior(par,r[4],r[2]) for r in rows])
    parentmax=max(parentmax,float(np.max(np.abs(np.log2(bb/gb[ix])))));gpc[ix]=priorC(rows,par)
    parentcells+=cells;parentschecked+=1;del par
par,cells=rebuild_parent(PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
cpc=priorC(c,par);bb=np.array([ref.prior(par,r[4],r[2]) for r in c]);parentmax=max(parentmax,float(np.max(np.abs(np.log2(bb/cb)))))
parentcells+=cells;parentschecked+=1;del par
with np.load(H/'C_PRIORS.npz') as z:
    priorerr=max(float(np.max(np.abs(gpc-z['propose']))),float(np.max(np.abs(cpc-z['confirm']))))
assert parentmax<1e-12 and priorerr<1e-12
models=load(H/'MODEL.json');births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');result=load(H/'RESULT.json')
countcells=evals=nodeschecked=pathschecked=0;abooks={};aglyphs={};fallback={}
for kind in ('TRUE','SHUFFLE','JAMO'):
    gbook,gglyph=book(g,kind);abook,aglyph=book(a,kind);abooks[kind]=abook;aglyphs[kind]=aglyph
    gp=preparation(g,kind,gb,gpc,gbook,gglyph,True);cp=preparation(c,kind,cb,cpc,gbook,gglyph)
    propstate=load(H/(kind+'_PROP_COUNT_STATE.json'));assert propstate['doc_ids']==PROP
    total=count_array(abook).sum(axis=0);actual=count_array(gbook).reshape(-1,19)
    assert [dict(x) for x in propstate['doc_source_C']]==[{i:int(v) for i,v in enumerate(row) if v} for row in actual]
    state=load(H/(kind+'_COUNT_STATE.json'));assert state['fit_doc_ids']==A and state['kind']==kind
    assert [dict(x) for x in state['source_C']]==[{i:int(v) for i,v in enumerate(row) if v} for row in total]
    split=PROP
    left=np.array([[sum(abook[d][s].get(k,0) for d in split) for k in range(19)] for s in range(28)])
    right=np.array([[sum(abook[d][s].get(k,0) for d in A if d not in split) for k in range(19)] for s in range(28)])
    assert np.array_equal(left+right,total);countcells+=actual.size+total.size
    fallback[kind]={'PROP_source_count0_events':int(np.sum(gp['n']==0)),'CONF_source_count0_events':int(np.sum(cp['n']==0))}
    for mode,k in PATHS:
        if k!=kind:continue
        name=mode+'_'+kind;expected=replay(gp,mode);equal(expected,births[name]);evals+=len(expected['evaluations'])
        selected,check=confirmation(gp,cp,expected);equal(check,checks[name]);model=models[name]
        nodeschecked+=len(check['node_bank']);pathschecked+=len(check['path_bank']);assert model['nodes']==selected
        assert decode((H/(name+'_SELECTOR.bin')).read_bytes())==selected
        assert model['source_state_sha256']==sha(H/model['source_state_file'])
        assert model['group_C']==[[[k,int(v)] for k,v in enumerate(total[members(gm,28)].sum(axis=0)) if v] for gm,sm in selected]
    changed=[(r[0],r[1],46,r[3],r[4],r[5]) for r in b[:128]];assert np.array_equal(sources(changed,kind),sources(b[:128],kind))
del gp,cp,gpc,cpc
full,cells=rebuild_parent(A,ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json');parentcells+=cells;parentschecked+=1
bb=np.array([ref.prior(full,r[4],r[2]) for r in b]);bpc=priorC(b,full)
with np.load(ROOT/'_glim_factored_relation_write_b131_20261007'/'PREDICTIONS.npz') as z:oldq=z['probability'];oldmeta=z['rows']
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert actual.shape==(24040,53) and np.array_equal(actual[:,:49],oldq) and np.array_equal(meta,oldmeta)
assert np.array_equal(meta,np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in b]))
assert np.max(np.abs(np.log2(bb[:,0]/oldq[:,0])))<1e-12
pred=[oldq[:,i] for i in range(49)];prepared={}
for mode,kind in PATHS:
    if kind not in prepared:prepared[kind]=preparation(b,kind,bb,bpc,abooks[kind],aglyphs[kind])
    p=prepared[kind];out=bb[:,0].copy();out[p['idx']]=qprogram(p,models[mode+'_'+kind]['nodes']);pred.append(out)
    fallback[kind]['DEV_source_count0_events']=int(np.sum(p['n']==0))
pred=np.column_stack(pred);logerr=float(np.max(np.abs(np.log2(pred[:,49:]/actual[:,49:]))));assert logerr<1e-12
assert np.array_equal(actual[:,49],actual[:,52]) and fallback==result['fallback_events'];del prepared
with np.load(H/'DENSE_CHECKS.npz') as z:sd=z['probability'];sb=z['base'];snap=z['rows']
assert sd.shape==(2,4,11172);denseerr=masserr=0.
for si,row in enumerate([r for r in b if len(r[3])==2 and ref.han(r[2])][:2]):
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    base=np.array([ref.prior(full,r[4],r[2]) for r in grid]);pc=priorC(grid,full)
    assert np.max(np.abs(np.log2(base/sb[si])))<1e-12 and list(snap[si])==[row[0],row[1],*row[3]]
    for ki,(mode,kind) in enumerate(PATHS):
        p=preparation(grid,kind,base,pc,abooks[kind],aglyphs[kind]);q=qprogram(p,models[mode+'_'+kind]['nodes'])
        denseerr=max(denseerr,float(np.max(np.abs(np.log2(q/sd[si,ki])))))
        masserr=max(masserr,abs(math.fsum(map(float,q))-base[0,1]))
assert denseerr<1e-12 and masserr<1e-12
bits=-np.log2(actual);doc=np.array([r[0] for r in b]);db=np.array([bits[doc==d].sum(axis=0) for d in B]);total=bits.sum(axis=0)
assert np.max(np.abs(total-result['bits']))<1e-7 and np.max(np.abs(db-np.array(result['doc_bits'])))<1e-7
refs=[i for i in range(53) if i not in (15,47,48,49,52)];assert result['primary']==49 and result['references']==refs and len(refs)==48
draw=np.random.default_rng(13201).integers(0,13,(2000,13));sample=db[draw].sum(axis=1)
ci=np.quantile((sample[:,refs]-sample[:,49,None]).min(axis=1),[.025,.975])
gate=bool(all((total[i]-total[49])/24040>=.002 for i in refs) and ci[0]>0)
assert np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7 and gate==result['quality_gate']
fixture=load(H/'FIXTURE.json')
def scalar_fixture(view,nodes):
    output=[]
    for src,c in zip(fixture['src'],fixture['c']):
        counts=np.array(view)[0];N=int(counts[src].sum());sep=(counts[src,c]+64/19)/(N+64) if N else 1/19;pc=sep
        for gm,sm in nodes:
            if src not in members(gm,28) or c not in members(sm,19):continue
            selected=members(sm,19);group=counts[members(gm,28)].sum(axis=0);Ng=int(group[selected].sum());rS=len(selected)/19
            if N and Ng:pc=((int(counts[src,selected].sum())+64*rS)/(N+64))*((group[c]+64/19)/(Ng+64*rS))
        output.append((.9/11172+.9*pc/21/28)/2)
    return np.array(output)
initial=scalar_fixture(fixture['initial_view'],fixture['initial_nodes']);whole=scalar_fixture(fixture['initial_view'],[[3,ALLC]])
mixed=scalar_fixture(fixture['mixed_view'],fixture['mixed_nodes']);syntheticerr=0.
for expected,key in ((initial,'initial_q'),(whole,'whole_q'),(mixed,'mixed_q')):
    syntheticerr=max(syntheticerr,float(np.max(np.abs(np.log2(expected/fixture[key])))))
assert syntheticerr<1e-12
assert np.array_equal(initial,scalar_fixture(fixture['initial_view'],list(reversed(fixture['initial_nodes']))))
src=np.array(fixture['src']);C=np.array(fixture['c']);pc=(2*initial-.9/11172)/(.9/21/28)
assert abs(pc[0]/pc[1]-pc[19]/pc[20])<1e-12
for s in range(4):
    ix=np.flatnonzero(src==s);assert np.all(pc[ix]>0) and abs(math.fsum(map(float,pc[ix]))-1)<1e-12
    counts=np.array(fixture['initial_view'])[0,s];N=counts.sum();sep=(counts+64/19)/(N+64) if N else np.full(19,1/19)
    for sm in (3,12):assert abs(pc[ix][members(sm,19)].sum()-sep[members(sm,19)].sum())<1e-12
    assert np.max(np.abs(pc[ix][4:]-sep[4:]))<1e-12
assert np.any(whole!=initial) and fixture['order_independent'] and fixture['positive_C_and_normalized']
eq=fixture['equal_original_ratio'];weights=np.array(eq['weights']);counts=np.array(eq['view'])[0];eqout=[];eqsep=[]
for s,cval in zip(fixture['src'],fixture['c']):
    N=counts[s].sum();sep=(counts[s,cval]+64*weights[cval])/(N+64) if N else weights[cval];pc=sep
    if s in (0,1) and cval in (0,1):
        group=counts[:2].sum(axis=0);rS=weights[:2].sum();mass=(counts[s,:2].sum()+64*rS)/(N+64)
        pc=mass*(group[cval]+64*weights[cval])/(group[:2].sum()+64*rS)
    priorjoint=.9*weights[cval]/21/28
    eqout.append((priorjoint+.9*pc/21/28)/2);eqsep.append((priorjoint+.9*sep/21/28)/2)
assert np.max(np.abs(np.log2(np.array(eqout)/eq['q'])))<1e-12
assert np.max(np.abs(np.log2(np.array(eqsep)/eq['sep_q'])))<1e-12
assert np.max(np.abs(np.log2(np.array(eqout)/eqsep)))<1e-12
assert abs(eq['subset_mass_source0']-eq['subset_mass_source1'])>1e-8
# Decode nonempty bank programs too, even if the natural selector adopts NONE.
selectorpaths=load(H/'SELECTOR_PATHS.json')
for label,record in selectorpaths.items():assert decode(bytes.fromhex(record['hex']))==record['nodes']
for name,birth in births.items():
    for i,state in enumerate(birth['states']):
        assert selectorpaths[name+'_'+str(i)]['nodes']==state['nodes']
        for node in state['nodes']:
            assert node[0] in map(int,BANK['G']) and (node[1]==ALLC or node[1] in map(int,BANK['S']))
freeze=load(H/'MODEL_FREEZE.json');assert not freeze['B_rows_constructed'] and not freeze['B_scored']
assert sha(H/'MODEL.json')==freeze['model_sha256'] and sha(H/'POOLED_GLYPH_COUNTS.json')==freeze['pool_sha256']
for kind in ('TRUE','SHUFFLE','JAMO'):assert sha(H/(kind+'_COUNT_STATE.json'))==freeze['count_state_hashes'][kind]
assert evals==result['proposals_total']==3315;verify()
out={'status':'PASS','new_core_or_run_imported':False,'raw_used_parent_reconstructions':parentschecked,'parent_context_groups_checked':parentcells,
    'used_parent_layers':['U','c1','c2','u','RECENT'],'max_actual_parent_log2_error':parentmax,'max_C_prior_error':priorerr,
    'source_count_cells_checked':countcells,'proposals_checked':evals,'CONF_nodes_checked':nodeschecked,'CONF_paths_checked':pathschecked,
    'new_development_probabilities_checked':24040*4,'dense_probabilities_checked':int(sd.size),'max_prediction_log2_error':logerr,
    'max_dense_log2_error':denseerr,'max_H_mass_error':masserr,'encoder_codes_checked':11172,'selector_padding_and_shard_sum':'PASS',
    'target_blind_source_checked':True,'TRUE_JAMO_equivalence_checked':True,'independent_synthetic_probabilities_checked':int(initial.size*5),
    'equal_original_SEP_ratio_with_unequal_subset_masses_invariance':'PASS',
    'max_synthetic_log2_error':syntheticerr,'production_empty_and_mixed_fixtures_independently_replayed':True,
    'nonempty_and_null_literal_programs_independently_decoded':len(selectorpaths),
    'new_parent_fits':0,'full_OOF':False,'independent_final_test':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
