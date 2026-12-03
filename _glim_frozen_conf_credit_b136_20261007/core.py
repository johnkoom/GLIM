"""Frozen role/field CONF evidence only; no search, selection or deployment."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;PRIOR=ROOT/'_glim_joint_role_stage_b135_20261007'
sp=importlib.util.spec_from_file_location('b136_frozen_probability',PRIOR/'core.py');f=importlib.util.module_from_spec(sp);sp.loader.exec_module(f)
load=f.load;sha=f.sha
ARMS=['ROOT_SELECT_RAW','C_ONLY_TRUE','JOINT_REL_TRUE','JOINT_ABS_TRUE','JOINT_REL_SHUFFLE','JOINT_REL_JAMO']
NAMES=['BASE']+ARMS;FIELDS=['NONE','C','V','T'];SIZES=[0,19,399,11172]
def save(name,value):
    p=H/name;assert not p.exists(),p;p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for x in load(H/'LOCK.json')['files']:assert sha(x['path'])==x['sha256'],x['path']
def data():
    f.old.codec=json.loads(json.dumps(f.chain.make_codec()));f.old.perm=load(ROOT/'_glim_witness_conditions_b119_20261007'/'PERMUTATION.json')
    with np.load(ROOT/'_glim_natural_transport_b71_20261003'/'TRAIN_ROWS.npz') as z:
        docs={d:list(map(int,z['y'][z['doc']==d])) for d in sorted(f.chain.A)}
    g=f.parent.rows(docs,f.old.old.PROP);c=f.parent.rows(docs,f.old.old.CONF)
    meta=lambda rows:np.array([[r[0],r[1],r[2],len(r[3])==2,r[5]] for r in rows])
    with np.load(ROOT/'_glim_parent_excluded_credit_b128_20261007'/'CREDIT_PRIORS.npz') as z:
        assert np.array_equal(meta(g),z['rows_g']) and np.array_equal(meta(c),z['rows_conf']);gb=z['excluded'];cb=z['confirm']
    gd=f.words_data(g,gb);gp=f.helper.glyph_tables(gd,True);gs=f.old.old.tables(gd);wc=f.word_counts(g,gd)
    train=f.prepare(g,gd,gp,gs,wc,True);cd=f.words_data(c,cb);valid=f.prepare(c,cd,gp.sum(0),gs.sum(0),wc)
    return g,c,train,valid
def paths(m):
    out=[]
    def visit(t,path):
        if 'condition' not in t:out.append({'path':path,'field':t['field'],'mask':t['mask']});return
        for value,child in enumerate(t['children']):visit(child,path+[{'condition':m['conditions'][t['condition']],'value':bool(value)}])
    visit(m['tree'],[]);return out
def reconstruct(train):
    root=load(PRIOR/'ROOT_SELECT_PROPOSAL.json');models={'ROOT_SELECT_RAW':f.root_model(root['field'],train)};leaves={'ROOT_SELECT_RAW':[{'path':[],'field':root['field'],'mask':None}]}
    props={}
    for name in ARMS[1:]:
        m=load(PRIOR/(name+'_PROPOSAL.json'));models[name]=f.refit(m,train);leaves[name]=paths(m);props[name]=m
    return models,leaves,props
def evidence(model,d):
    N=len(d['y']);branch=np.zeros(N,dtype=np.int64) if model['type']=='ROOT' else f.old.route(model['tree'],f.old.matrix_for(model,d['words']))
    leaf_fields=[model['field']] if model['type']=='ROOT' else [x['field'] for x in f.old.leaves(model['tree'])]
    tabs=[model['counts']] if model['type']=='ROOT' else model['counts'];fields=np.array(leaf_fields,dtype=np.int64)[branch]
    n=np.zeros(N,dtype=np.int64);den=np.zeros(N,dtype=np.int64);p0=np.ones(N);pf=np.ones(N);q=d['q'].copy()
    for b,field in enumerate(leaf_fields):
        ix=np.flatnonzero(branch==b)
        if not field:continue
        tab=np.asarray(tabs[b],dtype=np.int64);z=f.target(d,field)[ix]
        n[ix]=tab[z];den[ix]=tab.sum() if field==1 else tab.reshape(-1,21 if field==2 else 28).sum(1)[z//(21 if field==2 else 28)]
        p0[ix]=d['parts'][ix,field-1];pf[ix]=np.where(den[ix]>0,(n[ix]+64*p0[ix])/(den[ix]+64),p0[ix])
        sub={k:d[k][ix] for k in ('y','c','cv','parts','base','q')};q[ix]=f.posterior(sub,field,tab)
    ratio=pf/p0;S=d['base'][:,1]*d['parts'].prod(1);w=S/(d['base'][:,0]+S)
    gain=np.log2(q/d['q']);struct=np.log2(ratio);formula=np.log2(1+w*(ratio-1));error=float(np.max(np.abs(formula-gain)));assert error<1e-12
    return {'q':q,'branch':branch,'field':fields,'n':n,'N':den,'p0':p0,'pf':pf,'ratio':ratio,'w':w,'gain':gain,'structure_gain':struct,'mixture_formula_error':error}
def grouping(d,e):
    field=e['field'];y=d['y'];val=np.where(field==1,y//588,np.where(field==2,y//28%21,np.where(field==3,y%28,-1)))
    prefix=np.where(field==2,y//588,np.where(field==3,y//28,-1));N=e['N']
    bins=np.select([N==0,N<16,N<64,N<256],[0,1,2,3],default=4);bins=np.where(field==0,-1,bins)
    return {'leaf':e['branch'][:,None],'doc':d['actual_doc'][:,None],'leaf_doc':np.column_stack([e['branch'],d['actual_doc']]),
        'field':field[:,None],'output_C':d['c'][:,None],'field_value':np.column_stack([field,val]),
        'field_prefix':np.column_stack([field,prefix]),'glyph':y[:,None],'field_support':np.column_stack([field,bins])}
def aggregates(d,e,rootq):
    groups={};rg=np.log2(e['q']/rootq)
    for name,keys in grouping(d,e).items():
        unique,inv=np.unique(keys,axis=0,return_inverse=True);count=np.bincount(inv);rows=[]
        stats={k:np.bincount(inv,weights=v,minlength=len(count)) for k,v in {'gain_BASE':e['gain'],'gain_ROOT_raw':rg,
            'structure_gain':e['structure_gain'],'positive_bits':np.maximum(e['gain'],0),'negative_bits':np.minimum(e['gain'],0),
            'positive_rows':e['gain']>1e-12,'negative_rows':e['gain']<-1e-12,'neutral_rows':np.abs(e['gain'])<=1e-12,'zero_prefix_rows':(e['field']>0)&(e['N']==0)}.items()}
        for i,key in enumerate(unique):rows.append({'key':key.tolist(),'rows':int(count[i]),**{k:int(v[i]) if k.endswith('_rows') else float(v[i]) for k,v in stats.items()}})
        assert abs(sum(x['gain_BASE'] for x in rows)-float(e['gain'].sum()))<1e-8
        assert abs(sum(x['gain_ROOT_raw'] for x in rows)-float(rg.sum()))<1e-8
        groups[name]=rows
    return {'gain_BASE':float(e['gain'].sum()),'gain_ROOT_raw':float(rg.sum()),'structure_gain_bits':float(e['structure_gain'].sum()),
        'positive_bits':float(np.maximum(e['gain'],0).sum()),'negative_bits':float(np.minimum(e['gain'],0).sum()),'partitions':groups}
def checks(e,d,name):
    cf=load(PRIOR/'CONFIRMATION.json');saved=cf['ROOT_SELECT' if name=='ROOT_SELECT_RAW' else name]
    assert abs(e['gain'].sum()-saved['gain_vs_BASE'])<1e-7
    docs=[float(e['gain'][d['actual_doc']==doc].sum()) for doc in sorted(f.old.old.CONF)]
    assert np.max(np.abs(np.array(docs)-saved['doc_gain_BASE']))<1e-7
    if name!='ROOT_SELECT_RAW':assert np.array_equal(np.bincount(e['branch'],minlength=len(saved['leaf_CONF_support'])),saved['leaf_CONF_support'])
def zero_checks(d):
    sub={k:d[k][:1] for k in ('y','c','cv','parts','base','q')};out=[]
    for field in range(1,4):
        q=f.posterior(sub,field,np.zeros(SIZES[field],dtype=np.int64));assert np.array_equal(q,sub['q']);out.append('ZERO_ALL_'+FIELDS[field])
    for field,radix in ((2,21),(3,28)):
        tab=np.zeros(SIZES[field],dtype=np.int64);prefix=int(f.target(sub,field)[0])//radix
        tab[((prefix+1)%(SIZES[field]//radix))*radix]=1
        assert np.array_equal(f.posterior(sub,field,tab),sub['q']);out.append('ZERO_PREFIX_'+FIELDS[field])
    return out
