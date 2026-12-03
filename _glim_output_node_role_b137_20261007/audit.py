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
def replay(d,mode,kind,ps,mm):
    N=len(d['y']);masks=[sum(1<<i for i,v in enumerate(mm[:,j]) if v) for j in range(len(ps))]
    losses={};choices={};splits=fields=0
    def ids(mask):
        out=[]
        while mask:b=mask&-mask;out.append(b.bit_length()-1);mask^=b
        return out
    @lru_cache(None)
    def choice(mask):
        nonlocal fields
        ix=ids(mask);base_loss=-math.fsum(math.log2(float(d['q'][i])) for i in ix)
        joint=Counter((int(d['doc'][i]),int(d['cv'][i])) for i in ix);tot=Counter();pre=Counter();docpre=Counter()
        for (doc,cv),n in joint.items():tot[cv]+=n;pre[cv//21]+=n;docpre[doc,cv//21]+=n
        bits=[]
        for i in ix:
            doc,cv,C=int(d['doc'][i]),int(d['cv'][i]),int(d['c'][i]);n=tot[cv]-joint[doc,cv];den=pre[C]-docpre[doc,C]
            pv=(n+64*float(d['parts'][i,1]))/(den+64)
            q=(float(d['base'][i,0])+float(d['base'][i,1])*float(d['parts'][i,0])*pv*float(d['parts'][i,2]))/2 if den else float(d['q'][i])
            bits.append(-math.log2(q))
        values=[base_loss,math.fsum(bits)];losses[format(mask,'x')]=values;fields+=2
        return (values[1],2) if values[1]<values[0]-1e-7 else (values[0],0)
    def choose(mask):
        key=format(mask,'x')
        if key in choices:return choices[key]
        balance=lambda pi:min((mask&masks[pi]).bit_count(),(mask^ (mask&masks[pi])).bit_count())
        selected=[];used=set()
        def pick(indices,take):
            for pi in sorted(indices,key=lambda i:(-balance(i),i)):
                yes=mask&masks[pi];no=mask^yes;part=min(yes,no)
                if balance(pi)<16 or part in used:continue
                used.add(part);selected.append(pi);take-=1
                if not take:break
        for role in (0,1):
            for op in ('PRESENT','HAN','LENGTH','EXACT'):pick([i for i,p in enumerate(ps) if p[:2]==[op,role]],1)
        for role in (0,1):
            for edge in ('FIRST','LAST'):
                for f in ('C','V','T'):pick([i for i,p in enumerate(ps) if p[:4]==['VALUE',role,edge,f]],1)
        if mode=='ABS':pick([i for i,p in enumerate(ps) if p[0]!='RELATION' and i not in selected],12)
        else:selected += [i for i,p in enumerate(ps) if p[0]=='RELATION' and balance(i)>=16]
        assert len(selected)<=32;choices[key]=selected;return selected
    def partition(mask,pi):
        nonlocal splits
        splits+=1;yes=mask&masks[pi];no=mask^yes;assert min(yes.bit_count(),no.bit_count())>=16;return no,yes
    @lru_cache(None)
    def one(mask):
        best=(choice(mask)[0],None,None)
        for pi in choose(mask):
            a,b=partition(mask,pi);val=choice(a)[0]+choice(b)[0]
            if val<best[0]-1e-7:best=(val,pi,(a,b))
        return best
    root=(1<<N)-1;best=(choice(root)[0],None)
    for pi in choose(root):
        groups=partition(root,pi);children=[one(g) for g in groups];v=sum(x[0] for x in children)
        if v<best[0]-1e-7:best=(v,(pi,groups,children))
    leaf=lambda mask:{'mask':format(mask,'x'),'field':choice(mask)[1]}
    tree=leaf(root)
    if best[1]:
        pi,groups,children=best[1];tree={'condition':pi,'children':[]}
        for mask,(_,cp,gr) in zip(groups,children):tree['children'].append(leaf(mask) if cp is None else {'condition':cp,'children':[leaf(g) for g in gr]})
    return {'mode':mode,'kind':kind,'c_only':False,'conditions':ps,'tree':tree,'split_evaluations':splits,'field_loss_evaluations':fields,
        'loss_table':losses,'candidate_trace':choices,'PROP_rows':N,'PROP_loss_root':choice(root)[0],'PROP_loss_tree':best[0]}
def count_model(m,d):
    b=r.route(m,d['words']);leaves=r.leaves(m['tree']);tabs=[]
    for j,leaf in enumerate(leaves):
        hist=Counter(int(d['y'][i])//28%21 for i in range(len(b)) if b[i]==j)
        tabs.append([hist.get(v,0) for v in range(21)] if leaf['field'] else [])
    return {**{k:m[k] for k in ('kind','conditions','tree')},'counts':tabs}
def qforest(m,d):
    out=d['q'].copy();branches=[]
    for C,node in enumerate(m['nodes']):
        unique=list(dict.fromkeys(d['words']));mapping=dict(zip(unique,r.route(node,unique)));b=np.array([mapping[w] for w in d['words']]);branches.append(b)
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
g=r.records(r.PROP);conf=r.records(r.CONF);gi=eligible(g);ci=eligible(conf)
assert len(g)==10668 and len(conf)==10026 and len(gi)==2040 and len(ci)==1999
with np.load(r.OLD/'CREDIT_PRIORS.npz') as z:gb=z['excluded'];cb=z['confirm']
par=r.parent_fit(r.PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
parent_error=float(np.max(np.abs(np.log2(np.array([r.ref.prior(par,x[4],x[2]) for x in conf])/cb))));assert parent_error<1e-12;del par
source,glyph=r.books(g);wordC={d:Counter((g[i][2]-0xac00)//588 for i in gi if g[i][0]==d) for d in r.PROP}
train,tp=make_data(g,gb,source,glyph,wordC,True);valid,vp=make_data(conf,cb,source,glyph,wordC,False)
props=load(H/'PROPOSALS.json');models={};fit_count=0;checked_splits=checked_fields=0
ps=r.conditions(train['words'],'TRUE');mm=r.matrix(ps,train['words'],'TRUE');whole=replay(train,'REL','TRUE',ps,mm);equal(whole,props['WHOLE_V']);fit_count+=1
checked_splits+=whole['split_evaluations'];checked_fields+=whole['field_loss_evaluations']
models['WHOLE_V']={'mode':'WHOLE','kind':'TRUE','C_addresses':r.codec['cho_values'],
    'nodes':[count_model(whole,sub(train,np.flatnonzero(train['c']==C))) for C in range(19)]}
for name in ARMS:
    kind=name.rsplit('_',1)[1];mode='ABS' if name=='PREFIX_ABS_TRUE' else 'REL';ps=r.conditions(train['words'],kind);mm=r.matrix(ps,train['words'],kind);nodes=[];pp=[]
    for C in range(19):
        ix=np.flatnonzero(train['c']==C);d=sub(train,ix)
        if len(ix):
            m=replay(d,mode,kind,ps,mm[ix]);fit_count+=1;nodes.append(count_model(m,d));pp.append(m)
            checked_splits+=m['split_evaluations'];checked_fields+=m['field_loss_evaluations']
        else:nodes.append({'kind':kind,'conditions':ps,'tree':{'mask':'0','field':0},'counts':[[]]});pp.append(None)
    equal(pp,props[name]);models[name]={'mode':mode,'kind':kind,'C_addresses':r.codec['cho_values'],'nodes':nodes}
equal(models,load(H/'MODEL.json'));assert r.sha(H/'MODEL.json')==load(H/'MODEL_FREEZE.json')['model_sha256']
# Reconstruct strong fixed controls from PROP Unicode counts.
source_hist={}
for words,y in zip(train['words'],train['y']):source_hist.setdefault(words[-1],Counter())[int(y)]+=1
serialized=load(H/'SOURCE_CONTROL.json');decoded={r.literal(key[0]):dict(hist) for key,hist in serialized['cells']};assert decoded==dict(source_hist)
sq=valid['q'].copy()
for i,(words,y) in enumerate(zip(valid['words'],valid['y'])):
    hist=source_hist.get(words[-1],{});N=sum(hist.values())
    if not N:continue
    C=int(y)//588;CV=int(y)//28;nc=sum(n for z,n in hist.items() if z//588==C);nv=sum(n for z,n in hist.items() if z//28==CV)
    p0=valid['parts'][i];parts=[(nc+64*p0[0])/(N+64),(nv+64*p0[1])/(nc+64),(hist.get(int(y),0)+64*p0[2])/(nv+64)]
    sq[i]=(valid['base'][i,0]+valid['base'][i,1]*math.prod(parts))/2
def oldq(proposal):
    gb=r.route(proposal,train['words']);b=r.route(proposal,valid['words']);leaves=r.leaves(proposal['tree']);out=valid['q'].copy()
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
leafstats={}
for name in ARMS:
    rows=[]
    for C,(node,p) in enumerate(zip(models[name]['nodes'],props[name])):
        leaves=r.leaves(node['tree']);ix=np.flatnonzero(valid['c']==C);b=routes[name][ix,C]
        rows.append({'C':C,'address':r.codec['cho_values'][C],'input_split':bool('condition' in node['tree']),
            'PROP_support':0 if p is None else p['PROP_rows'],'CONF_support':len(ix),'fields':[x['field'] for x in leaves],
            'CONF_leaf_support':np.bincount(b,minlength=len(leaves)).tolist(),'CONF_gain_vs_BASE':math.fsum(math.log2(float(qs[NAMES.index(name)][i])/float(valid['q'][i])) for i in ix)})
    leafstats[name]=rows
equal(leafstats,load(H/'LEAF_ACCOUNT.json'))
di=load(H/'DENSE_INPUTS.json');assert di['uniform_normalized_floor'] and not di['natural_R_dense'];equal(di['words'],valid['words'][:2]);dense=[];dense_routes=[]
for words in valid['words'][:2]:
    y=np.arange(11172);d={'y':y,'c':y//588,'cv':y//28,'words':[words]*11172,'parts':np.tile([1/19,1/21,1/28],(11172,1)),
        'base':np.tile([1/11172,1,1/19,1/399],(11172,1)),'q':np.full(11172,1/11172)};values=[]
    for name in ['WHOLE_V']+ARMS:
        q,b=qforest(models[name],d);assert np.all(b==b[0]) and np.all(q>0) and abs(math.fsum(q)-1)<1e-12
        assert np.max(np.abs(q.reshape(19,588).sum(1)-1/19))<1e-12;values.append(q);dense_routes.append(b[0].tolist())
    dense.append(values)
equal(dense_routes,di['routes'])
with np.load(H/'UNIFORM_DENSE.npz') as z:dense_error=float(np.max(np.abs(np.log2(np.array(dense)/z['probability']))));assert dense_error<1e-12
result=load(H/'RESULT.json');bits=-np.log2(prob);ids=sorted(r.CONF);docs=np.array([x[0] for x in conf]);db=np.array([bits[docs==d].sum(0) for d in ids]);bpc=bits.sum(0)/10026
draw=np.random.default_rng(13701).integers(0,7,(2000,7));samples=db[draw].sum(1);ci=np.quantile((samples[:,:5]-samples[:,5,None]).min(1),[.025,.975]).tolist()
gate=bool(all(bpc[i]-bpc[5]>=.002 for i in range(5)) and ci[0]>0);has_split=any(x['input_split'] for x in leafstats['PREFIX_REL_TRUE'])
equal(bpc.tolist(),result['bpc']);equal(db.tolist(),result['doc_bits']);equal(ci,result['strongest_doc_ci']);assert gate==result['numerical_quality_gate']
assert result['proposed_verdict']==('LIMITED_OUTPUT_NODE_ROLE_SIGNAL' if gate and has_split else 'NO_GAIN_IN_OUTPUT_NODE_ROLE_SCOPE')
assert result['new_natural_condition_fit_units']==fit_count and result['had_input_split']==has_split
assert result['PROP_split_evaluations']==checked_splits<=160160
assert result['PROP_field_loss_evaluations']==checked_fields<=1281588
assert result['new_adoptions']==0 and not result['B_rows_constructed'] and not result['B_scored'] and not result['CONF_prefix_selection']
outside=np.ones(10026,dtype=bool);outside[valid['idx']]=False;assert np.array_equal(prob[outside],np.tile(prob[outside,0,None],(1,9)))
# Empty-count models return exact BASE across every legal output.
empty={'kind':'TRUE','conditions':[],'tree':{'mask':'0','field':2},'counts':[[0]*21]};zero={'nodes':[empty]*19}
q,_=qforest(zero,d);assert np.array_equal(q,d['q'])
occupied={**empty,'counts':[[1]+[0]*20]};zero={'nodes':[occupied]+[empty]*18}
q,_=qforest(zero,d);assert np.array_equal(q[d['c']!=0],d['q'][d['c']!=0])
assert abs(math.fsum(q)-1)<1e-12 and np.any(q[d['c']==0]!=d['q'][d['c']==0])
assert load(H/'ZERO_CHECKS.json')=={'ZERO_ALL_V':True,'ZERO_PREFIX_V':True,'nonempty_prefix_used':True,'synthetic_model_fits':0}
r.verify();assert not (H/'AUDIT.json').exists()
out={'status':'PASS','new_core_or_run_imported':False,'encoder_codes_checked':11172,'raw_symbols_checked':20694,
    'independent_PROP_parent_reconstructions':r.parent_count,'max_parent_log2_error':parent_error,'natural_fit_units_replayed':fit_count,
    'proposal_splits_checked':checked_splits,'proposal_field_losses_checked':checked_fields,'proposal_aggregate_counters_independently_summed':True,
    'CONF_full_probabilities_checked':10026*9,'CONF_eligible_route_cells_checked':1999*19*5,'max_probability_log2_error':error,
    'uniform_dense_probabilities_checked':2*11172*5,'uniform_dense_max_log2_error':dense_error,
    'natural_R_dense_enumerated':False,'all_C_mass_preserved_in_uniform_fixtures':True,'all_dense_context_routes_target_blind':True,
    'zero_all_count_exact_BASE':True,'zero_prefix_count_exact_BASE':True,'TRUE_JAMO_independent_fit_and_predictions_equal':True,
    'CONF_prefix_selection':False,'B_rows_constructed':False,'B_scored':False,'whole_goal_status':'active','seconds_internal':time.perf_counter()-r.tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
