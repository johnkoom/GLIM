"""Independent Unicode counts, exhaustive reserved joint search, and outputs."""
import reference as r
from collections import Counter,defaultdict
from functools import lru_cache
import math,json,time,gc
np=r.np;H=r.H;ROOT=r.ROOT;load=r.load;sha=r.sha;equal=r.equal
ARMS=['ROOT_SELECT','SOURCE_FULL','CONTEXT_FULL','PAIR_FULL','C_ONLY_TRUE','JOINT_REL_TRUE','JOINT_ABS_TRUE','JOINT_REL_SHUFFLE','JOINT_REL_JAMO']
SEARCH=ARMS[4:];SIZES=[0,19,399,11172]
def word_book(rows):
    out=defaultdict(Counter)
    for row in rows:
        if len(row[3])==2 and r.ref.han(row[2]) and row[5] and len(row[4][3])==2 and all(row[4][3]):out[row[0]][(row[2]-0xac00)//588]+=1
    return out
def common(rows,base,source,glyph,word,loo=False):
    p=r.preparation(rows,base,source,glyph,loo);e=p['eligible'];parts=p['parts'][e].copy();bb=p['base'][e]
    views=[]
    for held in p['docs'] if loo else [None]:
        hist=sum((v for doc,v in word.items() if not loo or doc!=held),Counter());views.append([hist.get(c,0) for c in range(19)])
    views=np.array(views);dd=p['doc'][e] if loo else np.zeros(len(e),dtype=np.int64)
    parts[:,0]=(views[dd,p['c'][e]]+64*bb[:,2]/bb[:,1])/(views.sum(1)[dd]+64)
    return p,{'y':p['y'][e],'c':p['c'][e],'cv':p['cv'][e],'doc':p['doc'][e],'folds':p['folds'],
        'words':p['words'],'parts':parts,'base':bb,'q':(bb[:,0]+bb[:,1]*parts.prod(1))/2}
def zvalues(d,f):return (None,d['c'],d['cv'],d['y'])[f]
def histogram(y,f):
    if not f:return []
    z=y//(588 if f==1 else 28 if f==2 else 1);tab=np.zeros(SIZES[f],dtype=np.int64);np.add.at(tab,z,1);return tab.tolist()
def stage(d,f,tab):
    if not f:return d['q'].copy()
    tab=np.asarray(tab,dtype=np.int64);z=zvalues(d,f);num=tab[z]
    den=np.repeat(tab.sum(),len(z)) if f==1 else np.array([sum(row) for row in tab.reshape(-1,21 if f==2 else 28)])[z//(21 if f==2 else 28)]
    p=d['parts'].copy();p[:,f-1]=(num+64*p[:,f-1])/(den+64)
    out=(d['base'][:,0]+d['base'][:,1]*p[:,0]*p[:,1]*p[:,2])/2
    out[den==0]=d['q'][den==0];return out
def field_loss(d,ix,f):
    if not f:return float(-np.log2(d['q'][ix]).sum())
    z=zvalues(d,f)[ix];doc=d['doc'][ix];tab=np.zeros((d['folds'],SIZES[f]),dtype=np.int64);np.add.at(tab,(doc,z),1)
    total=tab.sum(0);num=total[z]-tab[doc,z]
    if f==1:den=total.sum()-tab.sum(1)[doc]
    else:
        width=21 if f==2 else 28;prefix=z//width;pre=tab.reshape(d['folds'],-1,width).sum(2);den=pre.sum(0)[prefix]-pre[doc,prefix]
    p=d['parts'][ix].copy();p[:,f-1]=(num+64*p[:,f-1])/(den+64);bb=d['base'][ix]
    q=(bb[:,0]+bb[:,1]*p[:,0]*p[:,1]*p[:,2])/2;q[den==0]=d['q'][ix][den==0]
    return float(-np.log2(q).sum())
def search(d,mode,kind,c_only):
    ps=r.conditions(d['words'],kind);mm=r.matrix(ps,d['words'],kind);N=len(mm)
    masks=[sum(1<<i for i in np.flatnonzero(mm[:,j]).tolist()) for j in range(len(ps))]
    losses={};traces={};evaluations=field_evals=0;allowed=range(2 if c_only else 4)
    @lru_cache(maxsize=None)
    def leaf(mask):
        nonlocal field_evals
        ix=np.array([i for i in range(N) if mask>>i&1],dtype=np.int64)
        scores=[field_loss(d,ix,f) for f in allowed];field_evals+=len(scores);assert field_evals<=16644
        losses[format(mask,'x')]=scores;chosen=0
        for f in allowed:
            if scores[f]<scores[chosen]-1e-7:chosen=f
        return scores[chosen],chosen
    def candidates(mask):
        key=format(mask,'x')
        if key in traces:return traces[key]
        selected=[];seen=set()
        def balance(i):return min((mask&masks[i]).bit_count(),(mask&~masks[i]).bit_count())
        def reserve(indices,limit):
            for i in sorted(indices,key=lambda j:(-balance(j),j)):
                yes=mask&masks[i];no=mask^yes;partition=min(yes,no)
                if balance(i)<16 or partition in seen:continue
                seen.add(partition);selected.append(i);limit-=1
                if not limit:break
        for role in (0,1):
            for op in ('PRESENT','HAN','LENGTH','EXACT'):reserve([i for i,p in enumerate(ps) if p[:2]==[op,role]],1)
        for role in (0,1):
            for edge in ('FIRST','LAST'):
                for f in ('C','V','T'):reserve([i for i,p in enumerate(ps) if p[:4]==['VALUE',role,edge,f]],1)
        if mode=='ABS':reserve([i for i,p in enumerate(ps) if p[0]!='RELATION' and i not in selected],12)
        else:selected.extend(i for i,p in enumerate(ps) if p[0]=='RELATION' and balance(i)>=16)
        assert len(selected)<=32;traces[key]=selected;return selected
    def split(mask,p):
        nonlocal evaluations
        evaluations+=1;assert evaluations<=2080
        yes=mask&masks[p];no=mask^yes;assert min(yes.bit_count(),no.bit_count())>=16;return no,yes
    @lru_cache(maxsize=None)
    def child(mask):
        value=leaf(mask)[0];chosen=None;parts=None
        for p in candidates(mask):
            ab=split(mask,p);score=sum(leaf(x)[0] for x in ab)
            if score<value-1e-7:value,chosen,parts=score,p,ab
        return value,chosen,parts
    root=(1<<N)-1;best=leaf(root)[0];chosen=None
    for p in candidates(root):
        ab=split(root,p);children=[child(x) for x in ab];value=sum(x[0] for x in children)
        if value<best-1e-7:best=value;chosen=(p,ab,children)
    terminal=lambda mask:{'mask':format(mask,'x'),'field':leaf(mask)[1]};tree=terminal(root)
    if chosen:
        p,ab,children=chosen;tree={'condition':p,'children':[]}
        for mask,(_,c,parts) in zip(ab,children):tree['children'].append(terminal(mask) if c is None else {'condition':c,'children':[terminal(x) for x in parts]})
    return {'mode':mode,'kind':kind,'c_only':c_only,'conditions':ps,'tree':tree,'split_evaluations':evaluations,
        'field_loss_evaluations':field_evals,'loss_table':losses,'candidate_trace':traces,'PROP_rows':N,
        'PROP_loss_root':leaf(root)[0],'PROP_loss_tree':best}
def tree_refit(m,d):
    out={k:m[k] for k in ('kind','conditions','tree')};branch=r.route(out,d['words'])
    out.update(type='TREE',counts=[histogram(d['y'][branch==i],n['field']) for i,n in enumerate(r.leaves(out['tree']))]);return out
def tree_read(m,d):
    b=r.route(m,d['words']);out=d['q'].copy()
    for i,n in enumerate(r.leaves(m['tree'])):
        ix=np.flatnonzero(b==i);sub={k:d[k][ix] for k in ('y','c','cv','parts','base','q')};out[ix]=stage(sub,n['field'],m['counts'][i])
    return out,b
def root_refit(f,d):return {'type':'ROOT','field':f,'counts':histogram(d['y'],f)}
def root_search(d):
    losses=[field_loss(d,np.arange(len(d['y'])),f) for f in range(4)];chosen=0
    for f in range(4):
        if losses[f]<losses[chosen]-1e-7:chosen=f
    return {'field':chosen,'losses':losses,'field_loss_evaluations':4}
def dg(gain,d):return [float(gain[d['doc']==i].sum()) for i in range(d['folds'])]
def root_confirm(proposal,g,d):
    m=root_refit(proposal['field'],g);q=stage(d,m['field'],m['counts']);gain=np.log2(q/d['q']);docs=dg(gain,d);penalty=3+math.log2(5)
    return {'accepted':bool(proposal['field'] and gain.sum()>penalty and sum(x>0 for x in docs)>=4 and len(d['y'])>=16),
        'field':proposal['field'],'gain_vs_BASE':float(gain.sum()),'doc_gain_BASE':docs,'support':len(d['y']),'penalty_bits':penalty},q
def confirm(m,g,d,rootq):
    deployed=tree_refit(m,g);q,b=tree_read(deployed,d);gain=np.log2(q/d['q']);rg=np.log2(q/rootq);docs=dg(gain,d);rd=dg(rg,d)
    L=len(r.leaves(m['tree']));support=np.bincount(b,minlength=L);trainb=r.route(m,g['words'])
    penalty=r.description(m)+L*(1 if m['c_only'] else 2)+math.log2(m['split_evaluations']+1)+math.log2(m['field_loss_evaluations']+1)
    accepted=bool('condition' in m['tree'] and min(support)>=16 and gain.sum()>penalty and rg.sum()>penalty and sum(x>0 for x in docs)>=4 and sum(x>0 for x in rd)>=4)
    return {'accepted':accepted,'gain_vs_BASE':float(gain.sum()),'gain_vs_ROOT_SELECT':float(rg.sum()),'doc_gain_BASE':docs,
        'doc_gain_ROOT_SELECT':rd,'leaf_PROP_support':np.bincount(trainb,minlength=L).tolist(),'leaf_CONF_support':support.tolist(),'penalty_bits':penalty}
def exact_model(mode,d):
    book=defaultdict(Counter)
    for w,y in zip(d['words'],d['y']):book[r.frozen_key(w,mode.removesuffix('_FULL'))][int(y)]+=1
    return {'type':mode,'cells':[[k,sorted(v.items())] for k,v in sorted(book.items())]}
def exact_read(m,d):
    lookup={tuple(tuple(tuple(x) for x in w) for w in k):dict(v) for k,v in m['cells']};cache={};out=d['q'].copy()
    for i,w in enumerate(d['words']):
        key=r.frozen_key(w,m['type'].removesuffix('_FULL'))
        if key not in cache:
            glyph=lookup.get(key,{});C=Counter();CV=Counter()
            for y,count in glyph.items():C[y//588]+=count;CV[y//28]+=count
            cache[key]=(glyph,C,CV,sum(glyph.values()))
        hist,C,CV,N=cache[key]
        if not N:continue
        y=int(d['y'][i]);c=y//588;cv=y//28;p=d['parts'][i]
        value=((C[c]+64*p[0])/(N+64))*((CV[cv]+64*p[1])/(C[c]+64))*((hist.get(y,0)+64*p[2])/(CV[cv]+64))
        out[i]=(d['base'][i,0]+d['base'][i,1]*value)/2
    return out
def read(m,base,p,d):
    out=base[:,0].copy();out[p['idx']]=p['sep'];out[p['idx'][p['eligible']]]=d['q']
    if m['type']=='BASE':return out
    q=stage(d,m['field'],m['counts']) if m['type']=='ROOT' else tree_read(m,d)[0] if m['type']=='TREE' else exact_read(m,d)
    out[p['idx'][p['eligible']]]=q;return out
g=r.records(r.PROP);c=r.records(r.CONF);a=r.records(r.A);b=r.records(r.B)
with np.load(r.OLD/'CREDIT_PRIORS.npz') as z:
    gb=z['excluded'];cb=z['confirm']
    for rows,k in ((g,'rows_g'),(c,'rows_conf')):assert np.array_equal(z[k],np.array([[x[0],x[1],x[2],len(x[3])==2,x[5]] for x in rows]))
parent_error=0.
for held in r.PROP:
    par=r.parent_fit([d for d in r.PROP if d!=held],r.OLD/('PARENT_EXCLUDE_'+str(held)+'.json'));ix=[i for i,x in enumerate(g) if x[0]==held]
    bb=np.array([r.ref.prior(par,g[i][4],g[i][2]) for i in ix]);parent_error=max(parent_error,float(np.max(np.abs(np.log2(bb/gb[ix])))));del par
par=r.parent_fit(r.PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
bb=np.array([r.ref.prior(par,x[4],x[2]) for x in c]);parent_error=max(parent_error,float(np.max(np.abs(np.log2(bb/cb)))));del par
assert parent_error<1e-12
gs,gg=r.books(g);gw=word_book(g);asource,ag=r.books(a);aw=word_book(a)
gp,train=common(g,gb,gs,gg,gw,True);cp,valid=common(c,cb,gs,gg,gw)
root=root_search(train);equal(root,load(H/'ROOT_SELECT_PROPOSAL.json'));rc,rootraw=root_confirm(root,train,valid)
equal(rc,load(H/'ROOT_SELECT_CONFIRMATION.json'));checks={'ROOT_SELECT':rc};proposals={};splits=fields=nodes=0
for name in SEARCH:
    kind=name.rsplit('_',1)[1];m=search(train,'ABS' if name=='JOINT_ABS_TRUE' else 'REL',kind,name=='C_ONLY_TRUE')
    equal(m,load(H/(name+'_PROPOSAL.json')));proposals[name]=m;ch=confirm(m,train,valid,rootraw);equal(ch,load(H/(name+'_CONFIRMATION.json')));checks[name]=ch
    splits+=m['split_evaluations'];fields+=m['field_loss_evaluations'];nodes+=len(m['candidate_trace'])
equal(checks,load(H/'CONFIRMATION.json'));assert splits<=10400 and fields<=83220
equal(proposals['JOINT_REL_TRUE'],{**proposals['JOINT_REL_JAMO'],'kind':'TRUE'});equal(checks['JOINT_REL_TRUE'],checks['JOINT_REL_JAMO'])
equal({'PROP_symbols':len(g),'CONF_symbols':len(c),'PROP_eligible':len(train['y']),'CONF_eligible':len(valid['y']),
    'PROP_docs':r.PROP,'CONF_docs':r.CONF,'B_rows_constructed':False,'new_natural_parent_fits':0,'condition_learning_paths':5,
    'proposal_split_evaluations':splits,'proposal_field_loss_evaluations':fields,'ROOT_SELECT_loss_evaluations':4},load(H/'INPUT_ACCOUNT.json'))
eligible=[x for x in a if len(x[3])==2 and r.ref.han(x[2]) and x[5] and len(x[4][3])==2 and all(x[4][3])]
afit={'words':[tuple(x[4][3]) for x in eligible],'y':np.array([x[2]-0xac00 for x in eligible])}
models={'ROOT_SELECT':root_refit(root['field'],afit) if rc['accepted'] else {'type':'BASE'}}
for mode in ARMS[1:4]:models[mode]=exact_model(mode,afit)
for name,m in proposals.items():models[name]=tree_refit(m,afit) if checks[name]['accepted'] else models['ROOT_SELECT']
equal(models,load(H/'MODEL.json'));pool=sum(ag.values(),Counter())
assert load(H/'POOLED_COUNTS.json')==[[y-0xac00,n] for y,n in sorted(pool.items())]
assert load(H/'SOURCE_C_COUNTS.json')==[[sum(asource[d][s].get(c,0) for d in r.A) for c in range(19)] for s in range(28)]
assert load(H/'WORD_C_COUNTS.json')==[sum(v.get(c,0) for v in aw.values()) for c in range(19)]
del g,c,a,gp,cp,train,valid,gb,cb;gc.collect()
full=r.parent_fit(r.A,ROOT/'_glim_conditional_fields_b114_20261006'/'PARENT.json')
bb=np.array([r.ref.prior(full,x[4],x[2]) for x in b]);p,d=common(b,bb,asource,ag,aw)
with np.load(ROOT/'_glim_role_output_b134_20261007'/'PREDICTIONS.npz') as z:previous=z['probability'];oldmeta=z['rows']
with np.load(H/'PREDICTIONS.npz') as z:actual=z['probability'];meta=z['rows']
assert actual.shape==(24040,71) and np.array_equal(actual[:,:62],previous) and np.array_equal(meta,oldmeta)
assert np.array_equal(meta,np.array([[x[0],x[1],x[2],len(x[3])==2,x[5]] for x in b]))
base_error=float(np.max(np.abs(np.log2(read({'type':'BASE'},bb,p,d)/previous[:,53]))));assert base_error<1e-12
pred=np.column_stack([read(models[n],bb,p,d) for n in ARMS]);error=float(np.max(np.abs(np.log2(pred/actual[:,62:]))));assert error<1e-12
assert np.all(actual>0) and np.all(actual<=1) and np.array_equal(actual[:,67],actual[:,70]);del previous,pred
with np.load(H/'DENSE_CHECKS.npz') as z:dense=z['probability'];densebase=z['base'];snap=z['rows']
assert dense.shape==(2,9,11172);dense_error=mass_error=0.;reads=[]
for si,ai in enumerate(p['eligible'][:2]):
    row=b[p['idx'][ai]];assert list(snap[si])==[row[0],row[1],row[2]]
    grid=[(row[0],row[1],y,row[3],row[4],row[5]) for y in range(0xac00,0xd7a4)]
    prior=np.array([r.ref.prior(full,x[4],x[2]) for x in grid]);pp,dd=common(grid,prior,asource,ag,aw)
    assert np.max(np.abs(np.log2(prior/densebase[si])))<1e-12
    for j,n in enumerate(ARMS):
        output=read(models[n],prior,pp,dd);dense_error=max(dense_error,float(np.max(np.abs(np.log2(output/dense[si,j])))))
        mass_error=max(mass_error,abs(math.fsum(map(float,output))-prior[0,1]));assert np.all(output>0)
    for n in SEARCH:
        m=proposals[n];mm=r.matrix(m['conditions'],dd['words'],m['kind']);branches=r.route(m,dd['words']);assert np.all(mm==mm[0]) and np.all(branches==branches[0])
        f=r.leaves(m['tree'])[branches[0]]['field'];reads.append({'doc':row[0],'pos':row[1],'model':n,'outputs_changed':11172,'branch':int(branches[0]),'field':f})
assert dense_error<1e-12 and mass_error<1e-12
equal({'dense_condition_reads':reads,'all_Han_outputs_changed':11172,'all_five_proposals_checked':True,'input_role_words_from_pre_target_state':True},load(H/'TARGET_BLIND.json'))
del full,pp,dd,grid,prior,mm;gc.collect()
syn=load(H/'SYNTHETIC.json');assert syn['role_examples']==192 and not syn['natural_quality']
with np.load(H/'SYNTHETIC_DENSE.npz') as z:syndense=z['probability']
assert syndense.shape==(2,2,2,11172);synthetic_error=0.;ssplits=sfields=0
for si,case in enumerate(('V','T')):
    words=[('가','나'),('나','나')]*48;yy=np.array([ord(x)-0xac00 for x in (('가','거') if case=='V' else ('가','각'))]*48);doc=np.array([(i//2)%6 for i in range(96)])
    glyph=np.zeros((6,11172),dtype=np.int64);np.add.at(glyph,(doc,yy),1);other=glyph.sum(0)[None]-glyph
    C=other.reshape(6,19,588).sum(2);CV=other.reshape(6,399,28).sum(2)
    parts=np.column_stack([(C[doc,yy//588]+64/19)/(C.sum(1)[doc]+64),(CV[doc,yy//28]+64/21)/(C[doc,yy//588]+64),(other[doc,yy]+64/28)/(CV[doc,yy//28]+64)])
    toy={'words':words,'y':yy,'c':yy//588,'cv':yy//28,'doc':doc,'folds':6,'base':np.tile([1/11172,1,1/19,1/399],(96,1)),'parts':parts,'q':(1/11172+parts.prod(1))/2}
    hist=glyph.sum(0);C=hist.reshape(19,588).sum(1);CV=hist.reshape(399,28).sum(1);yygrid=np.arange(11172)
    pp=np.column_stack([(C[yygrid//588]+64/19)/(C.sum()+64),(CV[yygrid//28]+64/21)/(C[yygrid//588]+64),(hist[yygrid]+64/28)/(CV[yygrid//28]+64)])
    td={'words':[words[0]]*11172,'y':yygrid,'c':yygrid//588,'cv':yygrid//28,'parts':pp,'base':np.tile([1/11172,1,1/19,1/399],(11172,1)),'q':(1/11172+pp.prod(1))/2}
    expected_fits={}
    for mi,mode in enumerate(('C_ONLY','JOINT')):
        m=search(toy,'REL','TRUE',mode=='C_ONLY');expected_fits[mode]=m;equal(m,syn['cases'][si]['fits'][mode]);ssplits+=m['split_evaluations'];sfields+=m['field_loss_evaluations']
        deployed=tree_refit(m,toy);pair=[]
        for wi,w in enumerate(words[:2]):
            td['words']=[w]*11172;output,branch=tree_read(deployed,td);pair.append(output)
            synthetic_error=max(synthetic_error,float(np.max(np.abs(np.log2(output/syndense[si,mi,wi])))));assert np.all(output>0) and abs(math.fsum(map(float,output))-1)<1e-12
        if mode=='C_ONLY':assert np.max(np.abs(pair[0]-pair[1]))<1e-12
        else:assert np.max(np.abs(pair[0]-pair[1]))>1e-6 and any(x['field']==(2 if case=='V' else 3) for x in r.leaves(m['tree']))
        for f in range(1,4):assert np.array_equal(stage(td,f,[0]*SIZES[f]),td['q'])
        for f,radix in ((2,21),(3,28)):
            tab=[1]+[0]*(SIZES[f]-1);output=stage(td,f,tab);empty=zvalues(td,f)//radix!=0;assert np.array_equal(output[empty],td['q'][empty])
    equal({'case':case,'role_examples':96,'fits':expected_fits,'distinct_Read_verified':True,'legal_support_and_mass':True,'zero_count_exact_BASE':True,'natural_quality':False},syn['cases'][si])
assert synthetic_error<1e-12 and ssplits<=8320 and sfields<=66576
result=load(H/'RESULT.json');bits=-np.log2(actual);ids=np.array([x[0] for x in b]);db=np.array([bits[ids==x].sum(0) for x in r.B]);total=bits.sum(0)
assert np.max(np.abs(total-result['bits']))<1e-7 and np.max(np.abs(db-result['doc_bits']))<1e-7 and np.max(np.abs(total/24040-result['bpc']))<1e-12
refs=[i for i in range(71) if i not in (15,52,61,67,70)];assert result['primary']==67 and result['references']==refs and result['doc_ids']==r.B
draw=np.random.default_rng(13501).integers(0,13,(2000,13));samples=db[draw].sum(1);ci=np.quantile((samples[:,refs]-samples[:,67,None]).min(1),[.025,.975])
scoregate=bool(all(total[i]/24040-total[67]/24040>=.002 for i in refs) and ci[0]>0);gate=bool(checks['JOINT_REL_TRUE']['accepted'] and 'condition' in proposals['JOINT_REL_TRUE']['tree'] and scoregate)
assert np.max(np.abs(ci-result['strongest_doc_ci']))<1e-7 and scoregate==result['numerical_score_gate'] and gate==result['quality_gate']
assert result['status']==('LIMITED_JOINT_ROLE_STAGE_GAIN' if gate else 'NO_GAIN_IN_JOINT_ROLE_STAGE_SCOPE')
assert result['CONF_adopted']=={k:v['accepted'] for k,v in checks.items()} and result['B_eligible']==len(d['y'])
for k,v in [('PROP_split_evaluations',splits),('PROP_field_loss_evaluations',fields),('ROOT_SELECT_loss_evaluations',4),('synthetic_split_evaluations',ssplits),('synthetic_field_loss_evaluations',sfields)]:assert result[k]==v
freeze=load(H/'MODEL_FREEZE.json');assert not freeze['B_rows_constructed'] and not freeze['B_scored']
for file,k in [('MODEL.json','model_sha256'),('POOLED_COUNTS.json','pooled_sha256'),('SOURCE_C_COUNTS.json','source_sha256'),('WORD_C_COUNTS.json','word_sha256')]:assert sha(H/file)==freeze[k]
r.verify()
out={'status':'PASS','new_core_or_run_imported':False,'encoder_codes_checked':11172,'raw_parent_reconstructions':r.parent_count,
    'parent_context_groups_checked':r.parent_groups,'max_parent_log2_error':parent_error,'BASE_B134_ROOT_max_log2_error':base_error,
    'proposal_split_evaluations_checked':splits,'proposal_field_losses_checked':fields,'ROOT_SELECT_losses_checked':4,'candidate_trace_nodes_checked':nodes,
    'CONF_paths_checked':6,'deployed_models_checked':9,'A_tree_count_refits_checked':sum(x['type']=='TREE' for x in models.values()),
    'new_development_probabilities_checked':24040*9,'dense_probabilities_checked':int(dense.size),'max_prediction_log2_error':error,
    'max_dense_log2_error':dense_error,'max_Han_mass_error':mass_error,'target_blind_dense_reads_checked':len(reads),
    'synthetic_role_examples':192,'synthetic_split_evaluations':ssplits,'synthetic_field_losses_checked':sfields,
    'max_synthetic_log2_error':synthetic_error,'synthetic_distinct_read_and_unseen_support':True,'zero_leaf_and_prefix_fallback_verified':True,
    'TRUE_JAMO_independent_fit_equal':True,'old_62_models_reused_unchanged':True,'whole_LM_cost_or_independent_final_test':False,'seconds_internal':time.perf_counter()-r.tick}
assert not (H/'AUDIT.json').exists();(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
