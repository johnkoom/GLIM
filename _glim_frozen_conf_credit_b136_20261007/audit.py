"""Unicode/Counter reconstruction of fixed CONF rows and all partitions."""
import reference as r
from collections import Counter,defaultdict
import math,time,json,gc
np=r.np;H=r.H;ROOT=r.ROOT;PRIOR=ROOT/'_glim_joint_role_stage_b135_20261007';load=r.load;sha=r.sha
ARMS=['ROOT_SELECT_RAW','C_ONLY_TRUE','JOINT_REL_TRUE','JOINT_ABS_TRUE','JOINT_REL_SHUFFLE','JOINT_REL_JAMO'];SIZES=[0,19,399,11172]
def equal(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys(),(a.keys(),b.keys())
        for k in a:equal(a[k],b[k])
    elif isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        for x,y in zip(a,b):equal(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-8,(a,b)
    else:assert a==b,(a,b)
def eligible(rows):return [i for i,x in enumerate(rows) if len(x[3])==2 and r.ref.han(x[2]) and x[5] and len(x[4][3])==2 and all(x[4][3])]
def paths(m):
    out=[]
    def visit(t,path):
        if 'condition' not in t:out.append({'path':path,'field':t['field'],'mask':t['mask']});return
        for value,child in enumerate(t['children']):visit(child,path+[{'condition':m['conditions'][t['condition']],'value':bool(value)}])
    visit(m['tree'],[]);return out
def model(m,y,words,root=False):
    if root:
        f=m['field'];z=y//(588 if f==1 else 28 if f==2 else 1);hist=Counter(map(int,z));tab=[hist.get(i,0) for i in range(SIZES[f])]
        return {'type':'ROOT','field':f,'counts':tab},np.zeros(len(y),dtype=np.int64),[{'path':[],'field':f,'mask':None}]
    out={k:m[k] for k in ('kind','conditions','tree')};branches=r.route(out,words);tabs=[]
    for b,leaf in enumerate(r.leaves(m['tree'])):
        f=leaf['field']
        if not f:tabs.append([]);continue
        ys=y[branches==b];hist=Counter(map(int,ys//(588 if f==1 else 28 if f==2 else 1)));tabs.append([hist.get(i,0) for i in range(SIZES[f])])
    out.update(type='TREE',counts=tabs);return out,branches,paths(m)
def read(m,words,ys,parts,base,q0):
    branches=np.zeros(len(ys),dtype=np.int64) if m['type']=='ROOT' else r.route(m,words)
    fs=[m['field']] if m['type']=='ROOT' else [x['field'] for x in r.leaves(m['tree'])];tabs=[m['counts']] if m['type']=='ROOT' else m['counts']
    compiled=[]
    for f,t in zip(fs,tabs):
        if not f:compiled.append(None);continue
        hist={i:n for i,n in enumerate(t) if n};prefix=Counter()
        for i,n in hist.items():prefix[0 if f==1 else i//(21 if f==2 else 28)]+=n
        compiled.append((hist,prefix))
    out={k:[] for k in ('q','branch','field','n','N','p0','pf','ratio','w','gain','structure_gain')}
    for i,(y,b) in enumerate(zip(ys,branches)):
        f=fs[b];n=N=0;p0=pf=1.
        if f:
            z=int(y)//(588 if f==1 else 28 if f==2 else 1);hist,pre=compiled[b];n=hist.get(z,0);N=pre[0 if f==1 else z//(21 if f==2 else 28)]
            p0=float(parts[i,f-1]);pf=(n+64*p0)/(N+64) if N else p0
        t=pf/p0;S=float(base[i,1]*parts[i,0]*parts[i,1]*parts[i,2]);w=S/(float(base[i,0])+S)
        q=(float(base[i,0])+S*t)/2 if f and N else float(q0[i]);gain=math.log2(q/float(q0[i]))
        values=[q,int(b),f,n,N,p0,pf,t,w,gain,math.log2(t)]
        for k,v in zip(out,values):out[k].append(v)
    return {k:np.array(v) for k,v in out.items()}
def partitions(e,docs,ys,rootq):
    names=['leaf','doc','leaf_doc','field','output_C','field_value','field_prefix','glyph','field_support'];groups={k:defaultdict(list) for k in names}
    for i,(doc,y) in enumerate(zip(docs,ys)):
        f=int(e['field'][i]);b=int(e['branch'][i]);N=int(e['N'][i]);c=int(y)//588
        value=c if f==1 else int(y)//28%21 if f==2 else int(y)%28 if f==3 else -1
        prefix=c if f==2 else int(y)//28 if f==3 else -1
        bucket=-1 if not f else 0 if N==0 else 1 if N<16 else 2 if N<64 else 3 if N<256 else 4
        keys=[(b,),(int(doc),),(b,int(doc)),(f,),(c,),(f,value),(f,prefix),(int(y),),(f,bucket)]
        for name,key in zip(names,keys):groups[name][key].append(i)
    rg=[math.log2(float(q)/float(rootq[i])) for i,q in enumerate(e['q'])];out={}
    for name,book in groups.items():
        rows=[]
        for key,ix in sorted(book.items()):
            gain=[float(e['gain'][i]) for i in ix]
            rows.append({'key':list(key),'rows':len(ix),'gain_BASE':math.fsum(gain),'gain_ROOT_raw':math.fsum(rg[i] for i in ix),
                'structure_gain':math.fsum(float(e['structure_gain'][i]) for i in ix),'positive_bits':math.fsum(max(x,0) for x in gain),
                'negative_bits':math.fsum(min(x,0) for x in gain),'positive_rows':sum(x>1e-12 for x in gain),'negative_rows':sum(x<-1e-12 for x in gain),
                'neutral_rows':sum(abs(x)<=1e-12 for x in gain),'zero_prefix_rows':sum(e['field'][i]>0 and e['N'][i]==0 for i in ix)})
        assert abs(math.fsum(x['gain_BASE'] for x in rows)-math.fsum(map(float,e['gain'])))<1e-8
        out[name]=rows
    return {'gain_BASE':math.fsum(map(float,e['gain'])),'gain_ROOT_raw':math.fsum(rg),'structure_gain_bits':math.fsum(map(float,e['structure_gain'])),
        'positive_bits':math.fsum(max(float(x),0) for x in e['gain']),'negative_bits':math.fsum(min(float(x),0) for x in e['gain']),'partitions':out}
g=r.records(r.PROP);conf=r.records(r.CONF);gi=eligible(g);ci=eligible(conf)
assert len(g)==10668 and len(conf)==10026 and len(gi)==2040 and len(ci)==1999
with np.load(r.OLD/'CREDIT_PRIORS.npz') as z:
    cb=z['confirm'];assert np.array_equal(z['rows_conf'],np.array([[x[0],x[1],x[2],len(x[3])==2,x[5]] for x in conf]))
par=r.parent_fit(r.PROP,ROOT/'_glim_witness_conditions_b119_20261007'/'PROPOSE_PARENT.json')
rb=np.array([r.ref.prior(par,x[4],x[2]) for x in conf]);parent_error=float(np.max(np.abs(np.log2(rb/cb))));assert parent_error<1e-12;del par
source,glyph=r.books(g);p=r.preparation(conf,cb,source,glyph);assert np.array_equal(p['idx'][p['eligible']],ci)
parts=p['parts'][p['eligible']].copy();base=cb[ci];wordC=Counter((g[i][2]-0xac00)//588 for i in gi)
for i,row in enumerate(conf[j] for j in ci):parts[i,0]=(wordC[(row[2]-0xac00)//588]+64*base[i,2]/base[i,1])/(len(gi)+64)
q0=(base[:,0]+base[:,1]*parts[:,0]*parts[:,1]*parts[:,2])/2
ys=np.array([conf[i][2]-0xac00 for i in ci]);gy=np.array([g[i][2]-0xac00 for i in gi]);gw=[tuple(g[i][4][3]) for i in gi];cw=[tuple(conf[i][4][3]) for i in ci]
docs=np.array([conf[i][0] for i in ci]);meta=np.array([[conf[i][0],conf[i][1],conf[i][2]] for i in ci])
equal({'words':cw,'rows':meta.tolist(),'all_words_from_pre_target_state':True},load(H/'ROLE_WORDS.json'))
models={};leafinfo={};events={}
for name in ARMS:
    original=load(PRIOR/('ROOT_SELECT_PROPOSAL.json' if name=='ROOT_SELECT_RAW' else name+'_PROPOSAL.json'))
    m,gb,pp=model(original,gy,gw,name=='ROOT_SELECT_RAW');models[name]=m;events[name]=read(m,cw,ys,parts,base,q0)
    support=np.bincount(gb,minlength=len(pp));count=np.bincount(events[name]['branch'],minlength=len(pp))
    if name!='ROOT_SELECT_RAW':assert np.array_equal(support,load(PRIOR/'CONFIRMATION.json')[name]['leaf_PROP_support'])
    else:assert support.tolist()==[load(PRIOR/'INPUT_ACCOUNT.json')['PROP_eligible']]
    leafinfo[name]=[{**v,'leaf':i,'PROP_support':int(support[i]),'CONF_support':int(count[i])} for i,v in enumerate(pp)]
equal(models,load(H/'FROZEN_PROP_COUNTS.json'));equal(leafinfo,load(H/'LEAVES.json'))
with np.load(H/'EVIDENCE.npz') as z:saved={k:z[k] for k in z.files}
assert np.array_equal(meta,saved['rows']);baseline_error=float(np.max(np.abs(np.log2(q0/saved['BASE']))));assert baseline_error<1e-12
assert np.max(np.abs(parts-saved['parts']))<1e-12 and np.max(np.abs(base-saved['base']))<1e-12
max_prob=max_terms=max_formula=0.;tables={};cf=load(PRIOR/'CONFIRMATION.json');rootq=events['ROOT_SELECT_RAW']['q']
for j,name in enumerate(ARMS):
    e=events[name]
    for k,v in e.items():
        actual=saved[k][:,j]
        if k in ('branch','field','n','N'):assert np.array_equal(v,actual),(name,k)
        elif k=='q':max_prob=max(max_prob,float(np.max(np.abs(np.log2(v/actual)))))
        else:max_terms=max(max_terms,float(np.max(np.abs(v-actual))))
    assert np.all(e['q']>0) and np.all(e['q']<=1)
    max_formula=max(max_formula,float(np.max(np.abs(np.log2(1+e['w']*(e['ratio']-1))-e['gain']))))
    tables[name]=partitions(e,docs,ys,rootq);ch=cf['ROOT_SELECT' if name=='ROOT_SELECT_RAW' else name]
    assert abs(tables[name]['gain_BASE']-ch['gain_vs_BASE'])<1e-7
    dg=[math.fsum(float(e['gain'][i]) for i in range(1999) if docs[i]==doc) for doc in r.CONF]
    assert np.max(np.abs(np.array(dg)-ch['doc_gain_BASE']))<1e-7
    if name!='ROOT_SELECT_RAW':assert abs(tables[name]['gain_ROOT_raw']-ch['gain_vs_ROOT_SELECT'])<1e-7
assert max_prob<1e-12 and max_terms<1e-12 and max_formula<1e-12;equal(tables,load(H/'GROUPS.json'))
for k in ('q','branch','field','n','N','p0','pf'):assert np.array_equal(events['JOINT_REL_TRUE'][k],events['JOINT_REL_JAMO'][k]),k
assert np.array_equal(events['JOINT_REL_TRUE']['branch'],events['JOINT_ABS_TRUE']['branch']) and np.array_equal(events['JOINT_REL_TRUE']['q'],events['JOINT_ABS_TRUE']['q'])
joint=tables['JOINT_REL_TRUE'];rare=[v['leaf'] for v in leafinfo['JOINT_REL_TRUE'] if any(x['condition']==['EXACT',1,'수'] and x['value'] for x in v['path'])];assert len(rare)==1
V=math.fsum(v['gain_BASE'] for v in joint['partitions']['field'] if v['key']==[2]);C=math.fsum(v['gain_BASE'] for v in joint['partitions']['field'] if v['key']==[1]);su=joint['partitions']['leaf'][rare[0]]['gain_BASE']
summary={'joint_BASE_gain':joint['gain_BASE'],'joint_ROOT_raw_gain':joint['gain_ROOT_raw'],'joint_V_leaves_gain':V,'joint_C_leaves_gain':C,
    'rare_su_leaf':rare[0],'rare_su_leaf_gain':su,'arithmetic_gain_outside_su_leaf':joint['gain_BASE']-su,
    'BASE_document_gains':joint['partitions']['doc'],'raw_positive_bits':joint['positive_bits'],'raw_negative_bits':joint['negative_bits'],
    'structure_distribution_gain_bits':joint['structure_gain_bits'],'mixture_joint_gain_bits':joint['gain_BASE']}
equal(summary,load(H/'SUMMARY.json'));result=load(H/'RESULT.json');equal(summary,result['summary'])
assert result['status']=='PRODUCTION_DECOMPOSITION_AUDIT_PENDING' and result['models']==['BASE']+ARMS
for k,v in [('PROP_symbols',10668),('CONF_symbols',10026),('PROP_eligible',2040),('CONF_eligible',1999),('row_model_probabilities',11994),('partition_tables',54),('fixed_PROP_sufficient_statistic_reconstructions',6)]:assert result[k]==v
assert all(result[k]==0 for k in ('new_parent_fits','new_condition_searches','new_field_selections','new_adoptions')) and not result['B_rows_constructed'] and not result['B_scored']
# Independent degenerate count checks: no fitted synthetic model.
zero=[]
for f in range(1,4):
    fixture={'type':'ROOT','field':f,'counts':[0]*SIZES[f]}
    ev=read(fixture,cw[:1],ys[:1],parts[:1],base[:1],q0[:1]);assert np.array_equal(ev['q'],q0[:1]) and ev['N'][0]==0
    zero.append('ZERO_ALL_'+['NONE','C','V','T'][f])
for f in (2,3):
    prefix=int(ys[0])//(588 if f==2 else 28);other=(prefix+1)%(19 if f==2 else 399)
    hist=Counter({other*(21 if f==2 else 28):1});assert sum(v for z,v in hist.items() if z//(21 if f==2 else 28)==prefix)==0
    fixture={'type':'ROOT','field':f,'counts':[hist.get(z,0) for z in range(SIZES[f])]}
    ev=read(fixture,cw[:1],ys[:1],parts[:1],base[:1],q0[:1]);assert np.array_equal(ev['q'],q0[:1]) and ev['N'][0]==0
    zero.append('ZERO_PREFIX_'+['NONE','C','V','T'][f])
assert result['zero_count_checks']==zero
r.verify();assert not (H/'AUDIT.json').exists()
out={'status':'PASS','new_core_or_run_imported':False,'new_search_or_selection_called':False,'encoder_codes_checked':11172,
    'independent_PROP_parent_reconstructions':r.parent_count,'parent_context_groups_checked':r.parent_groups,'max_parent_log2_error':parent_error,
    'raw_symbols_checked':20694,'PROP_eligible_checked':2040,'CONF_eligible_checked':1999,'fixed_count_reconstructions_checked':6,
    'probabilities_checked':11994,'numeric_evidence_terms_checked':1999*6*10,'partition_tables_checked':54,
    'partition_rows_checked':sum(len(rows) for t in tables.values() for rows in t['partitions'].values()),'BASE_max_log2_error':baseline_error,
    'max_probability_log2_error':max_prob,'max_evidence_term_error':max_terms,'max_mixture_formula_error':max_formula,
    'TRUE_JAMO_same':True,'JOINT_REL_ABS_same':True,'B135_adoption_and_evidence_unchanged':True,'B_rows_constructed':False,'B_scored':False,
    'whole_goal_status':'active','seconds_internal':time.perf_counter()-r.tick}
(H/'AUDIT.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(out))
