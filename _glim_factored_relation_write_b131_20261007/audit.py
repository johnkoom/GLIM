"""Independent Unicode/Counter learning replay and prediction verification."""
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
verify();tick=time.perf_counter();assert not(H/'AUDIT.json').exists()
sp=importlib.util.spec_from_file_location('b131_unicode_reference',ROOT/'_glim_node_credit_b117_20261006'/'reference.py')
ref=importlib.util.module_from_spec(sp);sp.loader.exec_module(ref)
sp=importlib.util.spec_from_file_location('b131_encoder_check',ROOT/'glim_encoder.py');enc=importlib.util.module_from_spec(sp);sp.loader.exec_module(enc)
codec=load(ROOT/'_glim_witness_conditions_b119_20261007'/'CODEC.json');perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
assert [int(enc.encode_syllable(chr(0xac00+i)),2) for i in range(11172)]==codec['native58']
PROP=[0,9,13,24,28,32];CONF=[38,49,53,69,80,84,88];A=PROP+CONF;B=[2,11,22,26,30,34,47,51,55,78,82,86,90]
KINDS=['TRUE','SHUFFLE','JAMO'];MODES=['COUPLED','FACTORED']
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
def book(rows,kind):
    ids=sorted({r[0] for r in rows});by={d:[Counter() for _ in range(28)] for d in ids};glyph={d:Counter() for d in ids}
    for r,s in zip(rows,sources(rows,kind)):
        if len(r[3])==2 and ref.han(r[2]):by[r[0]][int(s)][(r[2]-0xac00)//588]+=1;glyph[r[0]][r[2]]+=1
    return by,glyph
def count_array(by):
    return np.array([[[c.get(k,0) for k in range(19)] for c in by[d]] for d in sorted(by)],dtype=np.int64)
def preparation(rows,kind,base,by,glyph,loo=False):
    ids=sorted({r[0] for r in rows});active=np.array([i for i,r in enumerate(rows) if len(r[3])==2 and ref.han(r[2])],dtype=np.int64)
    selected=[rows[i] for i in active];src=sources(selected,kind);c=np.array([(r[2]-0xac00)//588 for r in selected],dtype=np.int64)
    doc=np.array([ids.index(r[0]) for r in selected],dtype=np.int64);bb=base[active]
    views=[];pools=[]
    for held in ids if loo else [None]:
        fit=[d for d in sorted(by) if not loo or d!=held]
        counts=[sum((by[d][s] for d in fit),Counter()) for s in range(28)]
        views.append([[v.get(k,0) for k in range(19)] for v in counts]);pools.append(ref.stats(sum((glyph[d] for d in fit),Counter())))
    view=np.array(views,dtype=np.int64);vd=doc if loo else np.zeros(len(selected),dtype=np.int64)
    parts=np.array([ref.conditional(pools[int(k)],r[2],tuple(b))[1] for k,r,b in zip(vd,selected,bb)]).reshape(-1,3)
    n=view.sum(axis=2)[vd,src];num=view[vd,src,c];prior=bb[:,2]/bb[:,1]
    pc=(num+64*prior)/(n+64);pc[n==0]=parts[n==0,0]
    q=(bb[:,0]+bb[:,1]*pc*parts[:,1]*parts[:,2])/2
    return {'src':src,'c':c,'doc':doc,'docs':ids,'idx':active,'base':bb,'view':view,'vd':vd,'n':n,'num':num,
        'prior':prior,'tail':parts[:,1]*parts[:,2],'pool_C':parts[:,0],'sep_pc':pc,'sep_q':q}
def members(mask):return [s for s in range(28) if mask&(1<<s)]
def qblock(d,mask,opcode,ix):
    # Direct count expressions, separate from the production E,N estimator.
    counts=np.sum(d['view'][:,members(mask),:],axis=1);v=d['vd'][ix]
    gn=counts.sum(axis=1)[v];gc=counts[v,d['c'][ix]];n=d['n'][ix];sc=d['num'][ix];prior=d['prior'][ix]
    if opcode==0:pc=(n*gc/np.maximum(gn,1)+64*prior)/(n+64)
    elif opcode==1:pc=(gn*sc/np.maximum(n,1)+64*prior)/(gn+64)
    else:assert opcode==2;pc=(gc+64*prior)/(gn+64)
    empty=(n==0)|(gn==0);pc[empty]=d['sep_pc'][ix][empty]
    r,h=d['base'][ix,0],d['base'][ix,1]
    return (r+h*pc*d['tail'][ix])/2
def qprogram(d,nodes):
    out=d['sep_q'].copy();used=0
    for m,op in nodes:
        assert not used&m;used|=m
        ix=np.flatnonzero(np.isin(d['src'],members(m)));out[ix]=qblock(d,m,op,ix)
    return out
def replay(d,mode):
    ops=[2] if mode=='COUPLED' else list(range(3));seen=sorted(set(map(int,d['src'])))
    blocks={1<<s:2 for s in seen};logsep=np.log2(d['sep_q']);logs=logsep.copy();cached={};ev=[];actions=[];states=[];cc=0
    def ix(mask):return np.flatnonzero(np.isin(d['src'],members(mask)))
    def state():
        nodes=[[m,op] for m,op in sorted(blocks.items()) if len(members(m))>1]
        states.append({'nodes':nodes,'score_bits':math.fsum(map(float,logs)),
            'gain_vs_separated_bits':math.fsum(map(float,logs-logsep))})
    def gain(key):
        a,b,op=key;ids=ix(a|b);new=np.log2(qblock(d,a|b,op,ids));return math.fsum(map(float,new-logs[ids]))
    def add(a,b,op):
        value=gain((a,b,op));cached[a,b,op]=value
        ev.append({'left':a,'right':b,'opcode':op,'raw_gain_bits':value,'created_at_action':len(actions),'events':len(ix(a|b))})
    state();keys=sorted(blocks)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:
            for op in ops:add(a,b,op)
    while cached:
        key=min(cached,key=lambda k:(-round(cached[k],7),k));value=cached[key]
        if round(value,7)<=0:break
        a,b,op=key;m=a|b;ids=ix(m);untouched=logs.copy();logs[ids]=np.log2(qblock(d,m,op,ids))
        use=np.ones(len(logs),dtype=bool);use[ids]=False;assert np.array_equal(logs[use],untouched[use])
        del blocks[a],blocks[b];blocks[m]=op
        cached={k:v for k,v in cached.items() if k[0] not in (a,b) and k[1] not in (a,b)}
        if cached:
            check=min(cached);assert abs(gain(check)-cached[check])<1e-7;cc+=1
        actions.append({'left':a,'right':b,'merged':m,'opcode':op,'raw_gain_bits':value});state()
        for other in sorted(blocks):
            if other!=m:
                x,y=sorted((other,m))
                for opcode in ops:add(x,y,opcode)
    assert len(ev)<=len(ops)*729 and len(actions)<=27
    return {'mode':mode,'seen_sources':seen,'states':states,'evaluations':ev,'actions':actions,
        'remaining_best_raw_gain_bits':max(cached.values(),default=None)},cc
def equal(e,a):
    if isinstance(e,dict):
        assert e.keys()==a.keys()
        for k in e:equal(e[k],a[k])
    elif isinstance(e,list):
        assert len(e)==len(a)
        for x,y in zip(e,a):equal(x,y)
    elif isinstance(e,float):assert abs(e-a)<1e-7,(e,a)
    else:assert e==a,(e,a)
def description(nodes):return 7+30*len(nodes) if nodes else 0
def confirmation(g,c,birth):
    bank=[s['nodes'] for s in birth['states']];nodes=sorted({tuple(n) for path in bank for n in path});books={};records=[]
    for mask,op in nodes:
        gi=np.flatnonzero(np.isin(g['src'],members(mask)));ci=np.flatnonzero(np.isin(c['src'],members(mask)))
        gain=np.log2(qblock(c,mask,op,ci)/c['sep_q'][ci]);db=[math.fsum(float(v) for v,doc in zip(gain,c['doc'][ci]) if doc==i) for i in range(len(c['docs']))]
        total=math.fsum(map(float,gain));penalty=30+math.log2(len(nodes)+1);reasons=[]
        if len(gi)<16:reasons.append('PROP_GROUP_SUPPORT')
        if len(ci)<16:reasons.append('CONF_GROUP_SUPPORT')
        if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
        if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        row={'mask':mask,'opcode':op,'support_propose':len(gi),'support_confirm':len(ci),'gain_bits':total,
            'doc_gain_bits':db,'penalty_bits':penalty,'accepted':not reasons,'rejection_reasons':reasons}
        records.append(row);books[mask,op]=row
    paths=[]
    for proposed in bank:
        ns=[books[tuple(n)] for n in proposed if books[tuple(n)]['accepted']];selected=[[n['mask'],n['opcode']] for n in ns]
        total=math.fsum(n['gain_bits'] for n in ns);db=[math.fsum(n['doc_gain_bits'][i] for n in ns) for i in range(len(c['docs']))]
        penalty=description(selected)+math.log2(len(bank)+1);reasons=[]
        if not selected:reasons.append('NONE')
        if selected and total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
        if selected and sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        paths.append({'proposed_nodes':proposed,'nodes':selected,'gain_bits':total,'doc_gain_bits':db,
            'description_bits':description(selected),'penalty_bits':penalty,'score':total-penalty,'accepted':not reasons,'rejection_reasons':reasons})
    good=[p for p in paths if p['accepted']];selected=min(good,key=lambda p:(-round(p['score'],7),p['nodes']))['nodes'] if good else []
    return selected,{'node_bank':records,'path_bank':paths,'node_count':len(nodes),'path_count':len(bank)}
g=records(PROP);c=records(CONF);a=records(A);b=records(B)
with np.load(OLD/'CREDIT_PRIORS.npz') as z:
    gb=z['excluded'];cb=z['confirm']
    assert np.array_equal(z['rows_g'],np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in g]))
    assert np.array_equal(z['rows_conf'],np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in c]))
manifest=load(OLD/'CREDIT_PARENT_FITS.json')
assert [m['heldout_doc'] for m in manifest]==PROP
for m in manifest:
    assert m['fit_doc_ids']==[d for d in PROP if d!=m['heldout_doc']]
    assert sha(OLD/m['parent_file'])==m['parent_sha256']
births=load(H/'BIRTHS.json');checks=load(H/'CONFIRMATION.json');models=load(H/'MODEL.json');r=load(H/'RESULT.json')
countstates={};gbdata={};fallback={};evals=actions=nodeschecked=pathschecked=cachechecks=countcells=0
for kind in KINDS:
    gbook,gglyph=book(g,kind);abook,aglyph=book(a,kind)
    gp=preparation(g,kind,gb,gbook,gglyph,True);cp=preparation(c,kind,cb,gbook,gglyph)
    propstate=load(H/(kind+'_PROP_COUNT_STATE.json'));assert propstate['doc_ids']==PROP
    counts=count_array(gbook);actual=np.zeros((6*28,19),dtype=np.int64)
    for i,row in enumerate(propstate['doc_source_C']):
        for k,n in row:actual[i,k]=n
    assert np.array_equal(actual,counts.reshape(6*28,19));countcells+=actual.size
    total=count_array(abook).sum(axis=0);state=load(H/(kind+'_COUNT_STATE.json'));countstates[kind]=total
    assert state['kind']==kind and state['fit_doc_ids']==A
    assert [dict(x) for x in state['source_C']]==[{k:int(n) for k,n in enumerate(row) if n} for row in total]
    split=[d for d in A[:6]];left=np.array([[[sum(abook[d][s].get(k,0) for d in split) for k in range(19)] for s in range(28)]])[0]
    right=np.array([[sum(abook[d][s].get(k,0) for d in A if d not in split) for k in range(19)] for s in range(28)])
    assert np.array_equal(left+right,total);countcells+=total.size
    fallback[kind]={'PROP_source_count0_events':int(np.sum(gp['n']==0)),'CONF_source_count0_events':int(np.sum(cp['n']==0))}
    for mode in MODES:
        expected,cc=replay(gp,mode);equal(expected,births[kind][mode]);cachechecks+=cc
        evals+=len(expected['evaluations']);actions+=len(expected['actions'])
        selected,check=confirmation(gp,cp,expected);equal(check,checks[kind][mode]);nodeschecked+=len(check['node_bank']);pathschecked+=len(check['path_bank'])
        model=models[mode+'_'+kind];assert model['nodes']==selected
        assert model['source_state_sha256']==sha(H/model['source_state_file'])
        assert model['group_C']==[[[k,int(v)] for k,v in enumerate(total[members(m)].sum(axis=0)) if v] for m,op in selected]
        blob=(H/(mode+'_'+kind+'_SELECTOR.bin')).read_bytes();bits=''.join(format(v,'08b')[::-1] for v in blob)
        version=int(bits[:2][::-1],2);K=int(bits[2:7][::-1],2)
        got=[[int(bits[7+30*i:35+30*i][::-1],2),int(bits[35+30*i:37+30*i][::-1],2)] for i in range(K)]
        assert version==0 and K==len(selected) and got==selected and len(blob)==math.ceil((7+30*K)/8)
        assert not any(x=='1' for x in bits[7+30*K:])
    changed=[(x[0],x[1],46,x[3],x[4],x[5]) for x in b[:128]];assert np.array_equal(sources(changed,kind),sources(b[:128],kind))
# Decode the existing A parent into independent Unicode state keys; no new parent fit.
inverse={v:chr(0xac00+i) for i,v in enumerate(codec['native58'])}
def word(key):return ''.join(inverse[v] if t=='G' else chr(v) for t,v in key)
full={}
for name,rr in load(ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json').items():
    full[name]={}
    for key,counts,N in rr:
        logical=tuple(key) if name in ('U','c1','c2') else word(key) if name=='u' else tuple(word(w) for w in key)
        hist=dict(counts);assert sum(hist.values())==N
        hh={y:n for y,n in hist.items() if ref.han(y)};glyph,nh,C,CV=ref.stats(hh)
        full[name][logical]=(hist,N,nh,C,CV)
bb=np.array([ref.prior(full,row[4],row[2]) for row in b])
with np.load(OLD/'PREDICTIONS.npz') as z:oldq=z['probability'];oldmeta=z['rows']
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert actual.shape==(24040,49) and np.array_equal(actual[:,:43],oldq) and np.array_equal(meta,oldmeta)
assert np.array_equal(meta,np.array([[row[0],row[1],row[2],len(row[3])==2,row[5]] for row in b]))
pred=[oldq[:,i] for i in range(43)];abooks={};aglyphs={};denseerr=masserr=0.
for kind,refidx in zip(KINDS,(7,11,15)):
    abook,aglyph=book(a,kind);abooks[kind]=abook;aglyphs[kind]=aglyph
    bp=preparation(b,kind,bb,abook,aglyph);fallback[kind]['DEV_source_count0_events']=int(np.sum(bp['n']==0))
    assert np.max(np.abs(np.log2(bp['sep_q']/oldq[bp['idx'],refidx])))<1e-12
    for mode in MODES:
        out=bb[:,0].copy();out[bp['idx']]=qprogram(bp,models[mode+'_'+kind]['nodes']);pred.append(out)
pred=np.column_stack(pred);logerr=float(np.max(np.abs(np.log2(pred[:,43:]/actual[:,43:]))));assert logerr<1e-12
assert np.array_equal(actual[:,43:45],actual[:,47:49]) and fallback==r['fallback_events']
with np.load(H/'DENSE_CHECKS.npz') as z:sd=z['probability'];sb=z['base'];snap=z['rows']
assert sd.shape==(2,6,11172)
for si,row in enumerate([row for row in b if len(row[3])==2 and ref.han(row[2])][:2]):
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    base=np.array([ref.prior(full,x[4],x[2]) for x in grid]);assert np.max(np.abs(np.log2(base/sb[si])))<1e-12
    assert list(snap[si])==[row[0],row[1],*row[3]]
    for ki,kind in enumerate(KINDS):
        p=preparation(grid,kind,base,abooks[kind],aglyphs[kind])
        for mi,mode in enumerate(MODES):
            q=qprogram(p,models[mode+'_'+kind]['nodes']);denseerr=max(denseerr,float(np.max(np.abs(np.log2(q/sd[si,ki*2+mi])))))
            masserr=max(masserr,abs(math.fsum(map(float,q))-base[0,1]))
assert denseerr<1e-12 and masserr<1e-12
bits=-np.log2(actual);doc=np.array([x[0] for x in b]);db=np.array([bits[doc==d].sum(axis=0) for d in B]);total=bits.sum(axis=0)
assert np.max(np.abs(total-r['bits']))<1e-7 and np.max(np.abs(db-np.array(r['doc_bits'])))<1e-7
refs=[i for i in range(49) if i not in (15,44,47,48)];assert r['primary']==44 and r['references']==refs
draw=np.random.default_rng(13101).integers(0,13,(2000,13));sample=db[draw].sum(axis=1)
ci=np.quantile((sample[:,refs]-sample[:,44,None]).min(axis=1),[.025,.975])
gate=bool(all((total[i]-total[44])/24040>=.002 for i in refs) and ci[0]>0)
assert np.max(np.abs(ci-r['strongest_doc_ci']))<1e-7 and gate==r['quality_gate']
fixtures=load(H/'FIXTURE.json');fixtureeval=0
for label in ('STABLE','NULL'):
    synthetic=[]
    for doc in range(6):
        for s in range(4):
            for i in range(128 if label=='STABLE' else 19*8):
                out=int(i%8==0) if s<2 else int(i%8!=0)
                if label=='NULL':out=i%19
                synthetic.append((doc,len(synthetic),0xac00+out*588,(0xac00,0xac00+s),None,False))
    by,glyph=book(synthetic,'TRUE');base=np.tile([.9/11172,.9,.9/19,.9/399],(len(synthetic),1))
    d=preparation(synthetic,'TRUE',base,by,glyph,True)
    for mode in MODES:
        replayed,cc=replay(d,mode);equal(replayed,fixtures[label+'_'+mode]);fixtureeval+=len(replayed['evaluations'])
assert fixtures['production_empty_and_mixed_opcode']=={'checks':6,'passed':True}
freeze=load(H/'MODEL_FREEZE.json');assert not freeze['B_rows_constructed'] and not freeze['B_scored']
assert sha(H/'MODEL.json')==freeze['sha256'] and sha(H/'POOLED_GLYPH_COUNTS.json')==freeze['pool_sha256']
for kind in KINDS:assert sha(H/(kind+'_COUNT_STATE.json'))==freeze['count_state_hashes'][kind]
assert evals==r['proposals_total']<=8748
verify();out={'status':'PASS','new_core_imported':False,'source_count_cells_checked':countcells,'merge_proposals_checked':evals,
    'merge_actions_checked':actions,'unaffected_cache_checks':cachechecks,'CONF_nodes_checked':nodeschecked,'CONF_paths_checked':pathschecked,
    'new_development_probabilities_checked':24040*6,'dense_probabilities_checked':int(sd.size),'max_prediction_log2_error':logerr,
    'max_dense_log2_error':denseerr,'max_H_mass_error':masserr,'encoder_codes_checked':11172,'selector_padding_and_shard_sum':'PASS',
    'target_blind_source_checked':True,'TRUE_JAMO_equivalence_checked':True,'synthetic_replay_proposals_checked':fixtureeval,
    'production_empty_branch_assertions_recorded':True,'frozen_excluded_parent_audit_inherited':True,'new_parent_fits':0,
    'full_OOF':False,'independent_final_test':False,'seconds_internal':time.perf_counter()-tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
