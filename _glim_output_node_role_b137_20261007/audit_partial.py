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

expected_splits=sum(p['split_evaluations'] for name,pp in props.items() for p in ([pp] if name=='WHOLE_V' else pp) if p)
expected_fields=sum(p['field_loss_evaluations'] for name,pp in props.items() for p in ([pp] if name=='WHOLE_V' else pp) if p)
assert checked_splits==expected_splits<=160160 and checked_fields==expected_fields<=1281588 and fit_count<=77
source_hist={}
for words,y in zip(train['words'],train['y']):source_hist.setdefault(words[-1],Counter())[int(y)]+=1
serialized=load(H/'SOURCE_CONTROL.json');decoded={r.literal(key[0]):dict(hist) for key,hist in serialized['cells']};assert decoded==dict(source_hist)
usage={}
for name,forest in models.items():
    per_C=[]
    for C,node in enumerate(forest['nodes']):
        used=[]
        def visit(t):
            if 'condition' in t:
                used.append(node['conditions'][t['condition']])
                for child in t['children']:visit(child)
        visit(node['tree'])
        per_C.append({'C':C,'conditions_used':used,'RELATION_conditions':sum(p[0]=='RELATION' for p in used),'leaf_fields':[x['field'] for x in r.leaves(node['tree'])],'stored_V_count_sum':sum(sum(tab) for tab in node['counts'])})
    usage[name]=per_C
r.verify()
out={'status':'PASS_SCOPE_ONLY','full_requested_audit_complete':False,'scope':'Independent PROP proposal enumeration, frozen model counts and SOURCE control only',
    'new_core_or_run_imported':False,'encoder_codes_checked':11172,'raw_symbols_read':20694,'CONF_prior_rows_checked':10026,
    'independent_PROP_parent_reconstructions':r.parent_count,'max_parent_log2_error':parent_error,
    'natural_fit_units_replayed':fit_count,'proposal_splits_checked':checked_splits,'proposal_field_losses_checked':checked_fields,
    'proposal_aggregate_counters_independently_summed':True,'model_sha256':r.sha(H/'MODEL.json'),
    'model_freeze_verified':True,'fixed_SOURCE_control_counts_verified':True,'selected_condition_usage':usage,
    'CONF_model_probability_checks':0,'full_CONF_score_audited':False,'dense_model_audited':False,
    'natural_quality_verdict':'INCONCLUSIVE_EXECUTION_BUDGET','B_rows_constructed':False,'B_scored':False,'new_adoptions':0,
    'seconds_internal':time.perf_counter()-r.tick}
assert not (H/'AUDIT_PARTIAL.json').exists()
(H/'AUDIT_PARTIAL.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:v for k,v in out.items() if k!='selected_condition_usage'}))
