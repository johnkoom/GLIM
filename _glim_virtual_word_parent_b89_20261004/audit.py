import core as c
import math,pickle,re
from collections import Counter
import numpy as np

c.verify();freeze=c.load(c.H/'QUERY_FREEZE.json')
assert c.sha(c.H/'PARENTS.pkl')==freeze['PARENTS_sha256'] and c.sha(c.H/'PROBES.json')==freeze['PROBES_sha256']
with (c.H/'PARENTS.pkl').open('rb') as f:stored=pickle.load(f)
reg=c.load(c.B71/'REGISTRY.json');fold={int(d):i for i,docs in enumerate(reg['parent_docs']) for d in docs}
docs,offsets,data=c.train_documents();reference=[{n:{} for n,_ in c.LAYERS} for _ in (0,1)]
allstates=[];ally=[];alldoc=[];contexts={};rawchecked=0
# Independent parser: prefix slices and regex completion, not core.advance.
for doc,text in docs.items():
    previous=previous2=c.START;raw=[];copy=[];start=0
    for pos in range(len(text)+1):
        prefix=text[start:pos];target=ord(text[pos]) if pos<len(text) else c.EOS
        on=len(raw)>=2 and len(prefix)<=4 and re.fullmatch('[가-힣]*',prefix) is not None
        state=c.State(previous2,previous,prefix,tuple(raw),tuple(copy));allstates.append(state);ally.append(target);alldoc.append(doc)
        if not prefix:contexts[(doc,pos)]=state
        i=offsets[doc]+pos
        assert bool(data['active'][i])==on and int(data['y'][i])==target
        if on:assert int(data['source'][i])==ord(raw[-1][-1])-0xac00
        addresses={'U':0,'c1':previous,'c2':(previous2,previous)}
        if on:addresses.update(u=prefix,RECENT=(raw[-1],prefix))
        for name,addr in addresses.items():reference[fold[doc]][name].setdefault(addr,Counter())[target]+=1
        if pos<len(text):
            if text[pos].isspace():
                match=re.fullmatch('([가-힣]+)[^가-힣]*',prefix)
                if match:raw=(raw+[match.group(1)])[-8:]
                if re.fullmatch('[가-힣]+',prefix):copy=(copy+[prefix])[-8:]
                start=pos+1
            previous2,previous=previous,target
        rawchecked+=1
assert reference==stored and len(allstates)==len(data['y'])
print('INDEPENDENT RAW/COUNTS PASS',rawchecked,flush=True)

compiled=[]
for parent in reference:
    out={}
    for name,table in parent.items():
        addrs=sorted(table);index={a:i for i,a in enumerate(addrs)}
        entries=sorted((index[a]*c.RADIX+y,v) for a,counts in table.items() for y,v in counts.items())
        out[name]={'index':index,'total':np.array([sum(table[a].values()) for a in addrs],float),
                   'key':np.array([k for k,v in entries],np.uint64),'count':np.array([v for k,v in entries],float)}
    compiled.append(out)

def vector_one(states,targets,parent):
    assert len(states)==len(targets)
    targets=np.array(targets,np.uint64);p=np.full(len(states),c.UNIFORM)
    on=np.array([len(s.raw_history)>=2 and len(s.prefix)<=4 and re.fullmatch('[가-힣]*',s.prefix) is not None for s in states])
    for name,alpha in c.LAYERS:
        table=compiled[parent][name]
        if name=='U':addresses=[0]*len(states)
        elif name=='c1':addresses=[s.previous for s in states]
        elif name=='c2':addresses=[(s.previous2,s.previous) for s in states]
        elif name=='u':addresses=[s.prefix for s in states]
        else:addresses=[(s.raw_history[-1],s.prefix) if s.raw_history else None for s in states]
        ids=np.array([table['index'].get(a,-1) for a in addresses]);valid=ids>=0;safe=np.maximum(ids,0)
        query=safe.astype(np.uint64)*np.uint64(c.RADIX)+targets
        pos=np.searchsorted(table['key'],query);bounded=np.minimum(pos,len(table['key'])-1)
        hit=valid&(pos<len(table['key']))&(table['key'][bounded]==query)
        count=np.where(hit,table['count'][bounded],0);total=np.where(valid,table['total'][safe],0)
        updated=(count+alpha*p)/(total+alpha)
        p=np.where(on,updated,p) if name in ('u','RECENT') else updated
    return p

def query(state,targets,mode):
    states=[state]*len(targets)
    if mode=='CHAR_MIX':return (vector_one(states,targets,0)+vector_one(states,targets,1))/2
    return vector_one(states,targets,int(mode))

with np.load(c.B71/'TRAIN_CACHE.npz') as z:old=z['p']
with np.load(c.H/'TRAIN_REPLAY.npz') as z:main=z['p']
index=np.array([1-fold[d] for d in alldoc]);replayed=np.empty(len(ally))
for parent in (0,1):
    ix=np.flatnonzero(index==parent);replayed[ix]=vector_one([allstates[i] for i in ix],[ally[i] for i in ix],parent)
scalarerror=float(max(np.max(abs(replayed-old)),np.max(abs(replayed-main))));assert scalarerror<1e-12

records=c.load(c.B77/'TRAIN_RECORDS.json')
with np.load(c.B77/'TRAIN_L.npz') as z:L=z['L']
worderror=0.
for i,r in enumerate(records):
    d,pos=int(r['doc']),int(r['pos']);state=contexts[(d,pos)]
    assert r['sources']==list(reversed(state.copy_history))
    take=replayed[offsets[d]+pos:offsets[d]+pos+len(r['w'])+1]
    lp=math.fsum(map(math.log,take));worderror=max(worderror,abs(lp-r['lp']),abs(lp-float(L[i,0])))
assert worderror<1e-10
print('INDEPENDENT TRAIN REPLAY PASS',len(replayed),len(records),flush=True)

D={int(k):v for k,v in c.load(c.B77/'BOUNDARY.json').items()}
boundaries=[y for y in range(c.EOS) if not 0xd800<=y<=0xdfff and chr(y).isspace()]+[c.EOS]
assert set(D)==set(boundaries) and abs(math.fsum(D.values())-1)<1e-12
model=next(m for m in c.load(c.B77/'MODEL.json') if m['kind']=='COUNT_ROUTE')
local={tuple(k):v for k,v in zip(model['keys'],model['weights'])}
def reference_word(state,word,mode):
    lp=0.
    for char in word:
        lp+=math.log(float(query(state,[ord(char)],mode)[0]))
        state=c.State(state.previous,ord(char),state.prefix+char,state.raw_history,state.copy_history)
    terminal=query(state,boundaries,mode)
    return {d:lp+math.log(float(p)) for d,p in zip(boundaries,terminal)},math.exp(lp)*math.fsum(map(float,terminal))

probes=c.load(c.H/'PROBES.json');virtual=c.load(c.H/'VIRTUAL_QUERIES.json');result=c.load(c.H/'RESULT.json')
selected=[];counts=Counter()
for r in records:
    doc,pos=int(r['doc']),int(r['pos']);s=contexts[(doc,pos)]
    if len(s.raw_history)>=2 and len(s.copy_history)>=2 and 1<=len(s.copy_history[-1])<=16 and counts[fold[doc]]<16:
        selected.append((doc,pos));counts[fold[doc]]+=1
assert selected==[(p['doc'],p['pos']) for p in probes] and len(virtual)==64
maxprob=maxmass=maxgradient=maxZ=0.;atoms=0;mixdifference=0.
for row in virtual:
    probe=probes[row['probe']];state=contexts[(probe['doc'],probe['pos'])]
    assert state==c.state_from_json(probe['state'])
    mode=row['mode'];source=state.copy_history[-1];expected_outputs=[]
    for _,position,field,value in c.PROGRAMS:
        if field=='IDENTITY':expected_outputs.append(source);continue
        position=len(source)-1 if position=='LAST' else position
        if not 0<=position<len(source):expected_outputs.append(None);continue
        code=ord(source[position])-0xac00;cho=code//588;jung=(code//28)%21;jong=code%28
        if field=='CHO':cho=value
        elif field=='JUNG':jung=value
        else:jong=value
        expected_outputs.append(source[:position]+chr(0xac00+588*cho+28*jung+jong)+source[position+1:])
    assert expected_outputs==row['outputs']
    hist=state.copy_history;key=tuple(hist.count(w) for w in hist);weight=local.get(key,model['global'])
    sources=list(reversed(hist));none=math.fsum([weight[0],*weight[len(sources)+1:]])
    R={};base_masses={}
    for word in row['query_words']:
        joint,mass=reference_word(state,word,mode);base_masses[word]=mass;hit=math.fsum(weight[j+1] for j,x in enumerate(sources) if x==word)
        R[word]=none*mass+hit
        assert 0<=mass<=1 and 0<=R[word]<=1
        maxmass=max(maxmass,abs(R[word]-row['R'][word]['mass']),abs(mass-row['base'][word]['mass']))
        for d,lp in joint.items():
            rp=float(np.logaddexp(math.log(none)+lp,math.log(D[d])+math.log(hit) if hit else -math.inf))
            maxprob=max(maxprob,abs(lp-row['base'][word]['joint'][str(d)]),abs(rp-row['R'][word]['joint'][str(d)]));atoms+=1
        if mode=='CHAR_MIX':
            j0,_=reference_word(state,word,0);j1,_=reference_word(state,word,1)
            wrong=float(np.logaddexp(j0[32],j1[32])-math.log(2));mixdifference=max(mixdifference,abs(wrong-joint[32]))
    values={word:math.fsum(t for t,x in zip(c.THETA,expected_outputs) if x==word) for word in row['selected']}
    # Independent original signed-delta formula, well-conditioned in this probe pool.
    Z=1+math.fsum(R[w]*math.expm1(values[w]) for w in row['selected'])
    maxZ=max(maxZ,abs(math.log(Z)-row['logZ']))
    target=row['provided_target'];gradient=[]
    for t,x in zip(c.THETA,expected_outputs):
        expectation=R[x]*math.exp(values[x])/Z if x is not None else 0
        gradient.append(expectation-int(x==target)+.7*t)
    maxgradient=max(maxgradient,max(abs(a-b) for a,b in zip(gradient,row['gradient_with_ridge'])))
    rest=1-math.fsum(R[w] for w in row['selected'])
    maxmass=max(maxmass,abs(rest-row['prepared']['rest']))
assert maxprob<1e-12 and maxmass<1e-12 and maxgradient<1e-12 and maxZ<1e-12
assert abs(mixdifference-result['wrong_word_mix_vs_character_mix_max_logprob_difference'])<1e-10 and mixdifference>1e-8
assert result['EOS_uniform_lower_bounds']==c.Parent(stored).bounds
c.save('AUDIT.json',{'status':'PASS','independent_regex_raw_rows':rawchecked,'independent_parent_counts_equal':True,
    'vectorized_sorted_lookup_TRAIN_scalar_max_error':scalarerror,'TRAIN_word_logprob_max_error':worderror,
    'past_only_probe_positions_verified':len(probes),'virtual_word_boundary_atoms_checked':atoms,
    'virtual_joint_logprob_max_error':maxprob,'virtual_word_mass_and_rest_max_error':maxmass,
    'independent_normalizer_max_error':maxZ,'independent_observed_gradient_max_error':maxgradient,
    'per_character_not_wholeword_parent_mix_verified':True,'scalar_normalization_and_EOS_lower_bound_contract':True,
    'provided_programs_not_natural_learning':True,'no_EVAL_or_protected_parse':True})
print('AUDIT PASS',atoms,flush=True)
