"""Independent Unicode/Counter fit replay and full CONF probability audit."""
import reference as r
from collections import Counter
from functools import lru_cache
import math,json,time
np=r.np;H=r.H;ROOT=r.ROOT;load=r.load;ARMS=['PREFIX_REL_TRUE','PREFIX_ABS_TRUE','PREFIX_REL_SHUFFLE','PREFIX_REL_JAMO']
NAMES=['BASE','GLOBAL_V','FROZEN_JOINT','SOURCE_FULL','WHOLE_V']+ARMS
def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-7,(a,b)
    else:assert a==b,(a,b)
def sub(d,ix):
    return {k:([v[i] for i in ix] if k=='words' else v[ix] if isinstance(v,np.ndarray) else v) for k,v in d.items()}
def eligible(rows):return [i for i,x in enumerate(rows) if len(x[3])==2 and r.ref.han(x[2]) and x[5] and len(x[4][3])==2 and all(x[4][3])]
def make_data(rows,base,source,glyph,wordC,loo):
    p=r.preparation(rows,base,source,glyph,loo);ix=eligible(rows);e=p['eligible'];assert np.array_equal(p['idx'][e],ix)
    parts=p['parts'][e].copy();docs=sorted(source);bb=base[ix]
    for j,i in enumerate(ix):
        fit=[d for d in docs if not loo or d!=rows[i][0]];c=(rows[i][2]-0xac00)//588
        N=sum(sum(wordC[d].values()) for d in fit);n=sum(wordC[d][c] for d in fit)
        parts[j,0]=(n+64*bb[j,2]/bb[j,1])/(N+64)
    y=np.array([rows[i][2]-0xac00 for i in ix]);words=[tuple(rows[i][4][3]) for i in ix]
    return {'y':y,'c':y//588,'cv':y//28,'parts':parts,'base':bb,'q':(bb[:,0]+bb[:,1]*parts.prod(1))/2,
        'doc':np.array([docs.index(rows[i][0]) if loo else 0 for i in ix]),'folds':len(docs),'words':words,'idx':np.array(ix)},p
def direct_route(m,words):
    leaves=r.leaves(m['tree']);positions={id(t):i for i,t in enumerate(leaves)};cache={}
    for pair in dict.fromkeys(words):
        node=m['tree']
        while 'condition' in node:node=node['children'][int(r.predicate(m['conditions'][node['condition']],pair,m['kind']))]
        cache[pair]=positions[id(node)]
    return np.array([cache[w] for w in words],dtype=np.int64)
def count_model(m,d):
    b=direct_route(m,d['words']);leaves=r.leaves(m['tree']);tabs=[]
    for j,leaf in enumerate(leaves):
        hist=Counter(int(d['y'][i])//28%21 for i in range(len(b)) if b[i]==j)
        tabs.append([hist.get(v,0) for v in range(21)] if leaf['field'] else [])
    return {**{k:m[k] for k in ('kind','conditions','tree')},'counts':tabs}
def qforest(m,d):
    out=d['q'].copy();branches=[]
    for C,node in enumerate(m['nodes']):
        unique=list(dict.fromkeys(d['words']));mapping=dict(zip(unique,direct_route(node,unique)));b=np.array([mapping[w] for w in d['words']]);branches.append(b)
        fs=[x['field'] for x in r.leaves(node['tree'])]
        for i,y in enumerate(d['y']):
            if int(y)//588!=C or not fs[b[i]]:continue
            hist=node['counts'][b[i]];N=sum(hist)
            if not N:continue
            v=int(y)//28%21;pv=(hist[v]+64*float(d['parts'][i,1]))/(N+64)
            out[i]=(float(d['base'][i,0])+float(d['base'][i,1])*float(d['parts'][i,0])*pv*float(d['parts'][i,2]))/2
    return out,np.array(branches).T
def full(q,valid,p,cb):
    out=cb[:,0].copy();out[p['idx']]=p['sep'];out[valid['idx']]=q;return out

PREV=ROOT/'_glim_output_node_role_b137_20261007'
g=r.records(r.PROP);conf=r.records(r.CONF);gi=eligible(g);ci=eligible(conf)
assert len(g)==10668 and len(conf)==10026 and len(gi)==2040 and len(ci)==1999
with np.load(r.OLD/'CREDIT_PRIORS.npz') as z:gb=z['excluded'];cb=z['confirm']
par=r.parent_fit(r.PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
parent_error=float(np.max(np.abs(np.log2(np.array([r.ref.prior(par,x[4],x[2]) for x in conf])/cb))));assert parent_error<1e-12;del par
source,glyph=r.books(g);wordC={d:Counter((g[i][2]-0xac00)//588 for i in gi if g[i][0]==d) for d in r.PROP}
train,tp=make_data(g,gb,source,glyph,wordC,True);valid,vp=make_data(conf,cb,source,glyph,wordC,False)
models=load(PREV/'MODEL.json');compiled=load(H/'COMPILED.json');instruction_checks=0
for name,forest in models.items():
    cm=compiled[name];assert cm['kind']==forest['kind'] and cm['C_addresses']==forest['C_addresses']
    assert len(cm['predicates'])==len(cm['instructions']) and len({json.dumps(p) for p in cm['predicates']})==len(cm['predicates'])
    used=set()
    for C,node in enumerate(forest['nodes']):
        ix=np.flatnonzero(train['c']==C);equal(count_model(node,sub(train,ix)),node)
        equal(cm['counts'][C],node['counts']);equal(cm['fields'][C],[x['field'] for x in r.leaves(node['tree'])])
        leaf=[0]
        def check_tree(t,ct):
            if 'condition' not in t:assert ct=={'leaf':leaf[0]};leaf[0]+=1;return
            assert set(ct)=={'test','children'} and len(t['children'])==len(ct['children'])==2
            j=ct['test'];equal(cm['predicates'][j],node['conditions'][t['condition']]);used.add(j)
            for x,y in zip(t['children'],ct['children']):check_tree(x,y)
        check_tree(node['tree'],cm['trees'][C])
    assert used==set(range(len(cm['predicates'])))
    kind=cm['kind'];z=np.arange(11172)
    mapped=np.array(r.perm) if kind=='SHUFFLE' else z
    codes=((mapped//588)<<10)|((mapped//28%21)<<5)|(mapped%28) if kind=='JAMO' else np.array(r.codec['native58'])[mapped]
    for p,inst in zip(cm['predicates'],cm['instructions']):
        if p[0] in ('VALUE','RELATION'):
            field=p[3];shift={'C':10,'V':5,'T':0}[field] if kind=='JAMO' else {'C':37,'V':23,'T':0}[field]
            width=5 if kind=='JAMO' else {'C':21,'V':14,'T':23}[field];mask=((1<<width)-1)<<shift
            assert inst[3]==mask
            if p[0]=='VALUE':
                value=p[4] if kind=='JAMO' else r.codec[{'C':'cho_values','V':'jung_values','T':'jong_values'}[field]][p[4]]
                assert inst==p[:3]+[mask,value<<shift]
                field_index=mapped//588 if field=='C' else mapped//28%21 if field=='V' else mapped%28
                assert np.array_equal((codes&mask)==inst[4],field_index==p[4]);instruction_checks+=11172
            else:assert inst==p[:3]+[mask]
        elif p[0]=='EXACT':
            expected=[]
            for ch in p[2]:
                y=ord(ch)
                if not r.ref.han(y):expected.append(['U',y]);continue
                a,v,t=r.ref.fields(y if kind!='SHUFFLE' else 0xac00+r.perm[y-0xac00])
                value=(a<<10)|(v<<5)|t if kind=='JAMO' else r.codec['native58'][a*588+v*28+t]
                expected.append(['G',value])
            assert inst==p[:2]+[expected]
        else:assert inst==p
source_hist={}
for words,y in zip(train['words'],train['y']):source_hist.setdefault(words[-1],Counter())[int(y)]+=1
serialized=load(PREV/'SOURCE_CONTROL.json');decoded={r.literal(key[0]):dict(hist) for key,hist in serialized['cells']};assert decoded==dict(source_hist)
sq=valid['q'].copy()
for i,(words,y) in enumerate(zip(valid['words'],valid['y'])):
    hist=source_hist.get(words[-1],{});N=sum(hist.values())
    if not N:continue
    C=int(y)//588;CV=int(y)//28;nc=sum(n for z,n in hist.items() if z//588==C);nv=sum(n for z,n in hist.items() if z//28==CV)
    p0=valid['parts'][i];parts=[(nc+64*p0[0])/(N+64),(nv+64*p0[1])/(nc+64),(hist.get(int(y),0)+64*p0[2])/(nv+64)]
    sq[i]=(valid['base'][i,0]+valid['base'][i,1]*math.prod(parts))/2
def oldq(proposal):
    gb=direct_route(proposal,train['words']);b=direct_route(proposal,valid['words']);leaves=r.leaves(proposal['tree']);out=valid['q'].copy()
    for leaf,node in enumerate(leaves):
        f=node['field'];radix=588 if f==1 else 28 if f==2 else 1
        hist=Counter(int(y)//radix for i,y in enumerate(train['y']) if gb[i]==leaf)
        for i,y in enumerate(valid['y']):
            if b[i]!=leaf or not f:continue
            z=int(y)//radix;N=sum(hist.values()) if f==1 else sum(n for k,n in hist.items() if k//(21 if f==2 else 28)==z//(21 if f==2 else 28))
            if not N:continue
            parts=valid['parts'][i].copy();parts[f-1]=(hist[z]+64*parts[f-1])/(N+64);out[i]=(valid['base'][i,0]+valid['base'][i,1]*parts.prod())/2
    return out
joint=oldq(load(ROOT/'_glim_joint_role_stage_b135_20261007'/'JOINT_REL_TRUE_PROPOSAL.json'))
tab=Counter(map(int,train['cv']));gv=valid['q'].copy()
for i,cv in enumerate(valid['cv']):
    N=sum(n for z,n in tab.items() if z//21==int(cv)//21)
    if N:
        parts=valid['parts'][i].copy();parts[1]=(tab[int(cv)]+64*parts[1])/(N+64);gv[i]=(valid['base'][i,0]+valid['base'][i,1]*parts.prod())/2
qs=[valid['q'],gv,joint,sq];routes={}
for name in ['WHOLE_V']+ARMS:q,b=qforest(models[name],valid);qs.append(q);routes[name]=b
prob=np.column_stack([full(q,valid,vp,cb) for q in qs]);assert np.array_equal(prob[:,5],prob[:,8])
with np.load(H/'PREDICTIONS.npz') as z:
    assert np.array_equal(z['rows'],np.array([[x[0],x[1],x[2]] for x in conf]));error=float(np.max(np.abs(np.log2(prob/z['probability']))));assert error<1e-12
with np.load(H/'ROUTES.npz') as z:
    for name,b in routes.items():assert np.array_equal(z[name],b)

di=load(H/'DENSE_INPUTS.json');assert not di['natural_R_dense'];equal(di['words'],valid['words'][:2]);dense=[];dense_routes=[]
for words in valid['words'][:2]:
    y=np.arange(11172);d={'y':y,'c':y//588,'cv':y//28,'words':[words]*11172,'parts':np.tile([1/19,1/21,1/28],(11172,1)),
        'base':np.tile([1/11172,1,1/19,1/399],(11172,1)),'q':np.full(11172,1/11172)};values=[]
    for name in ['WHOLE_V']+ARMS:
        q,b=qforest(models[name],d);assert np.all(b==b[0]) and np.all(q>0) and abs(math.fsum(q)-1)<1e-12
        assert np.max(np.abs(q.reshape(19,588).sum(1)-1/19))<1e-12;values.append(q);dense_routes.append(b[0].tolist())
    dense.append(values)
equal(dense_routes,di['routes'])
with np.load(H/'UNIFORM_DENSE.npz') as z:dense_error=float(np.max(np.abs(np.log2(np.array(dense)/z['probability']))));assert dense_error<1e-12
empty={'kind':'TRUE','conditions':[],'tree':{'mask':'0','field':2},'counts':[[0]*21]};zero={'nodes':[empty]*19}
q,b=qforest(zero,d);assert np.array_equal(q,d['q'])
occupied={**empty,'counts':[[1]+[0]*20]};zero={'nodes':[occupied]+[empty]*18};q,b=qforest(zero,d)
assert np.array_equal(q[d['c']!=0],d['q'][d['c']!=0]) and abs(math.fsum(q)-1)<1e-12 and np.any(q[d['c']==0]!=d['q'][d['c']==0])
assert load(H/'ZERO_CHECKS.json')=={'ZERO_ALL_V':True,'ZERO_PREFIX_V':True,'nonempty_prefix_used':True,'synthetic_model_fits':0}
result=load(H/'RESULT.json');bits=-np.log2(prob);ids=sorted(r.CONF);docs=np.array([x[0] for x in conf]);db=np.array([bits[docs==d].sum(0) for d in ids]);bpc=bits.sum(0)/10026
draw=np.random.default_rng(13701).integers(0,7,(2000,7));samples=db[draw].sum(1);ci=np.quantile((samples[:,:5]-samples[:,5,None]).min(1),[.025,.975]).tolist()
gate=bool(all(bpc[i]-bpc[5]>=.002 for i in range(5)) and ci[0]>0)
has_split=any('condition' in n['tree'] for n in models['PREFIX_REL_TRUE']['nodes'])
equal(bpc.tolist(),result['bpc']);equal(db.tolist(),result['doc_bits']);equal(ci,result['strongest_doc_ci']);assert gate==result['numerical_quality_gate']
assert result['had_input_split']==has_split
assert result['proposed_verdict']==('LIMITED_FROZEN_FOREST_SIGNAL' if gate and has_split else 'NO_GAIN_IN_FROZEN_FOREST_SCOPE')
assert result['new_learning_fits']==result['new_adoptions']==0 and not result['B_scored'] and not result['independent_final_test']
assert result['source_B137_MODEL_sha256']==r.sha(PREV/'MODEL.json') and result['compiled_sha256']==r.sha(H/'COMPILED.json')
outside=np.ones(10026,dtype=bool);outside[valid['idx']]=False;assert np.array_equal(prob[outside],np.tile(prob[outside,0,None],(1,9)))
d32=sub(train,np.arange(32));q32,b32=qforest(models['PREFIX_REL_TRUE'],d32)
with np.load(H/'BENCH_ROUTES.npz') as z:
    assert np.array_equal(z['indices'],np.arange(32))
    assert np.array_equal(z['old'],np.tile(b32[None],(3,1,1))) and np.array_equal(z['compiled'],z['old'])
bench=load(H/'BENCHMARK.json');assert bench['repeats']==3 and len(bench['old_cold_seconds'])==len(bench['compiled_cold_seconds'])==3
equal(bench['old_median'],float(np.median(bench['old_cold_seconds'])));equal(bench['compiled_median'],float(np.median(bench['compiled_cold_seconds'])))
assert bench['source_MODEL_json_bytes']==(PREV/'MODEL.json').stat().st_size and bench['compiled_all_five_json_bytes']==(H/'COMPILED.json').stat().st_size
for repeat in range(3):equal(load(H/f'BENCH_COMPILED_{repeat}.json'),compiled['PREFIX_REL_TRUE'])
r.verify();assert not (H/'AUDIT.json').exists()
out={'status':'PASS','new_core_or_run_imported':False,'encoder_codes_checked':11172,'raw_symbols_checked':20694,
    'independent_PROP_parent_reconstructions':r.parent_count,'max_parent_log2_error':parent_error,'new_learning_search_replays':0,
    'fixed_forest_count_nodes_checked':95,'VALUE_mask_cases_checked':instruction_checks,'CONF_full_probabilities_checked':10026*9,
    'CONF_route_cells_checked':1999*19*5,'max_probability_log2_error':error,'uniform_dense_probabilities_checked':2*11172*5,
    'uniform_dense_max_log2_error':dense_error,'natural_R_dense_enumerated':False,'uniform_C_mass_preserved':True,
    'zero_count_exact_BASE':True,'outside_eligible_exact_BASE':True,'benchmark_same_routes_checked':True,
    'benchmark_timings_remeasured':False,'B137_terminal_status_preserved':True,'B_scored':False,'new_adoptions':0,'seconds_internal':time.perf_counter()-r.tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
