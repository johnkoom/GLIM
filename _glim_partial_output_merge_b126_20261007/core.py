"""One conditional output stage learns count-sharing groups with full-Q credit."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172;ALL=(1<<28)-1
sp=importlib.util.spec_from_file_location('b126_fixed_helpers',ROOT/'_glim_relation_group_merge_b125_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
parent=old.parent;chain=old.chain;load=old.load;sha=old.sha;PROP=old.PROP;CONF=old.CONF;source=old.source
KINDS=['TRUE','SHUFFLE','JAMO'];FIELDS=['C','V','T'];SIZE={'C':19,'V':399,'T':M};FI={f:i for i,f in enumerate(FIELDS)}
NAMES=['R','FIXED','SUPPORT','SHARED','B119_JAMO','B124_GROW_TRUE','B125_SEPARATE_FULL']+[x+'_'+kind for kind in KINDS for x in ['SEPARATE_C','SEPARATE_V','SEPARATE_T','MERGE']]
PRIMARY=10;REFS=[i for i in range(19) if i not in (PRIMARY,18)]
def save(n,o):
    p=H/n;assert not p.exists(),p;p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def data(records,src,base=None):
    d=old.data(records,src,base);fs=np.array(chain.FIELDS,dtype=np.int64)[d['y']];d['c']=fs[:,0];d['cv']=fs[:,0]*21+fs[:,1]
    assert np.array_equal(d['c'],d['y']//588) and np.array_equal(d['cv'],d['y']//28)
    return d
def glyph_tables(d,folds=False):
    if not folds:return np.bincount(d['y'],minlength=M)
    return np.bincount(d['doc']*M+d['y'],minlength=len(d['docs'])*M).reshape(len(d['docs']),M)
def pooled_parts(d,tab,excluded=False):
    if excluded:
        total=tab.sum(axis=0);tc=tab.reshape(len(tab),19,21,28).sum(axis=(2,3));tv=tab.reshape(len(tab),399,28).sum(axis=2)
        nc=tc.sum(axis=0)[d['c']]-tc[d['doc'],d['c']];nv=tv.sum(axis=0)[d['cv']]-tv[d['doc'],d['cv']]
        ng=total[d['y']]-tab[d['doc'],d['y']];N=tab.sum()-tab.sum(axis=1)[d['doc']]
    else:
        nc=tab.reshape(19,21,28).sum(axis=(1,2))[d['c']];nv=tab.reshape(399,28).sum(axis=1)[d['cv']];ng=tab[d['y']];N=tab.sum()
    r,h,rc,rcv=d['base'].T
    return np.column_stack(((nc+64*rc/h)/(N+64),(nv+64*rcv/rc)/(nc+64),(ng+64*r/rcv)/(nv+64)))
def field_data(d,field,pool):
    out=dict(d);out['field']=field;out['pooled']=pool;out['out']=d['c'] if field=='C' else d['cv'] if field=='V' else d['y'];return out
def document_tables(d):
    k=SIZE[d['field']]
    return np.bincount((d['doc']*28+d['src'])*k+d['out'],minlength=len(d['docs'])*28*k).reshape(len(d['docs']),28,k)
def block_q(d,tab,idx):
    f=d['field'];total=tab.sum(axis=0);doc=d['doc'][idx];out=d['out'][idx]
    num=total[out]-tab[doc,out]
    if f=='C':N=tab.sum()-tab.sum(axis=1)[doc]
    else:
        width=21 if f=='V' else 28;den=tab.reshape(len(tab),-1,width).sum(axis=2);prefix=d['c'][idx] if f=='V' else d['cv'][idx]
        N=den.sum(axis=0)[prefix]-den[doc,prefix]
    assert np.all((num>=0)&(N>=0));r,h,rc,rcv=d['base'][idx].T;pri=(rc/h,rcv/rc,r/rcv)[FI[f]]
    p=d['pooled'][idx].copy();p[:,FI[f]]=(num+64*pri)/(N+64);q=(r+h*np.prod(p,axis=1))/2
    assert np.all((q>0)&(q<=1));return q
def members(mask):return [i for i in range(28) if mask>>i&1]

def mapping(groups):
    out=np.full(28,len(groups),dtype=np.int64)
    for i,m in enumerate(groups):out[members(m)]=i
    return out

def fit(d):
    start=time.perf_counter();tabs=document_tables(d);seen=sorted(set(map(int,d['src'])))
    blocks={1<<s:tabs[:,s,:].copy() for s in seen};del tabs
    ids={1<<s:np.flatnonzero(d['src']==s) for s in seen};logs=np.empty(len(d['y']))
    for m in blocks:logs[ids[m]]=np.log2(block_q(d,blocks[m],ids[m]))
    states=[{'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())}];evaluations=[];merges=[];cache={}
    def evaluate(a,b):
        ix=np.concatenate((ids[a],ids[b]));new=block_q(d,blocks[a]+blocks[b],ix)
        gain=float((np.log2(new)-logs[ix]).sum());cache[(a,b)]=gain
        evaluations.append({'left':a,'right':b,'gain_bits':gain,'created_at_merge':len(merges),'events':len(ix)})
    keys=sorted(blocks)
    for i,a in enumerate(keys):
        for b in keys[i+1:]:evaluate(a,b)
    while cache:
        pair=min(cache,key=lambda k:(-round(cache[k],7),k));gain=cache[pair]
        if round(gain,7)<=0:break
        a,b=pair;m=a|b;ix=np.concatenate((ids[a],ids[b]));tab=blocks[a]+blocks[b]
        logs[ix]=np.log2(block_q(d,tab,ix));del blocks[a],blocks[b],ids[a],ids[b]
        blocks[m]=tab;ids[m]=ix
        cache={k:v for k,v in cache.items() if a not in k and b not in k}
        merges.append({'left':a,'right':b,'merged':m,'gain_bits':gain});states.append({'groups':sorted(blocks),'doc_excluded_score':float(logs.sum())})
        for other in sorted(blocks):
            if other!=m:evaluate(*sorted((other,m)))
    assert len(evaluations)<=729 and len(merges)<=27
    return {'states':states,'pair_evaluations':evaluations,'merges':merges,'seen_sources':seen,
        'remaining_best_gain_bits':max(cache.values()) if cache else None,'fallback_sources':[s for s in range(28) if s not in seen],'score_digits':7,
        'R_doc_excluded':False,'full_OOF':False,'seconds':time.perf_counter()-start}
def stage_tables(d,groups):
    k=SIZE[d['field']];b=mapping(groups)[d['src']];tab=np.bincount(b*k+d['out'],minlength=(len(groups)+1)*k).reshape(len(groups)+1,k)
    tab[-1]=np.bincount(d['out'],minlength=k);return tab
def stage_q(d,groups,tab):
    b=mapping(groups)[d['src']];b=np.where(tab.sum(axis=1)[b]>0,b,len(groups));num=tab[b,d['out']];f=d['field']
    if f=='C':N=tab.sum(axis=1)[b]
    else:
        width=21 if f=='V' else 28;prefix=d['c'] if f=='V' else d['cv'];N=tab.reshape(len(tab),-1,width).sum(axis=2)[b,prefix]
    r,h,rc,rcv=d['base'].T;pri=(rc/h,rcv/rc,r/rcv)[FI[f]];p=d['pooled'].copy();p[:,FI[f]]=(num+64*pri)/(N+64)
    return (r+h*np.prod(p,axis=1))/2
def confirm(g,c,births,gpool,cpool):
    bank=[{'field':None,'groups':[]}]
    for field in FIELDS:
        for s in births[field]['states']:
            p={'field':field,'groups':s['groups']}
            if p not in bank:bank.append(p)
    r,h,rc,rcv=c['base'].T;q0=(r+h*np.prod(cpool,axis=1))/2;records=[]
    for candidate in bank:
        f,groups=candidate['field'],candidate['groups']
        if f is None:gain=np.zeros(len(r));sg=sc=[];desc=0
        else:
            gd=field_data(g,f,gpool);cd=field_data(c,f,cpool);q=stage_q(cd,groups,stage_tables(gd,groups));gain=np.log2(q/q0)
            mp=mapping(groups);sg=np.bincount(mp[g['src']],minlength=len(groups)+1)[:-1].tolist();sc=np.bincount(mp[c['src']],minlength=len(groups)+1)[:-1].tolist();desc=2+old.description(groups)
        db=np.bincount(c['doc'],weights=gain,minlength=len(c['docs'])).tolist();total=float(gain.sum());penalty=desc+math.log2(len(bank)+1)
        accepted=bool(f is not None and groups and min(sg+sc)>=16 and total>penalty and sum(x>0 for x in db)>=4);reasons=[]
        if f is None:reasons=['NONE']
        else:
            if not groups:reasons.append('NO_OBSERVED_GROUPS')
            elif min(sg)<16:reasons.append('PROP_GROUP_SUPPORT')
            if groups and min(sc)<16:reasons.append('CONF_GROUP_SUPPORT')
            if total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
            if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        records.append({**candidate,'support_propose':sg,'support_confirm':sc,'gain_bits':total,'doc_gain_bits':db,
            'description_bits':desc,'penalty_bits':penalty,'accepted':accepted,'score':total-penalty,'rejection_reasons':reasons})
    good=[r for r in records if r['accepted']]
    chosen=min(good,key=lambda r:(-round(r['score'],7),FI[r['field']],r['groups'])) if good else bank[0]
    return {'field':chosen['field'],'groups':chosen['groups']},records
def sparse(tab):return [[[int(i),int(row[i])] for i in np.flatnonzero(row)] for row in tab]
def dense(hist,field):
    tab=np.zeros((len(hist),SIZE[field]),dtype=np.int64)
    for j,h in enumerate(hist):
        for i,n in h:tab[j,i]=n
    return tab
def probability(records,src,model,pool,base):
    d=data(records,src,base);parts=pooled_parts(d,pool);q=base[:,0].copy();r,h,rc,rcv=d['base'].T
    q[d['idx']]=(r+h*np.prod(parts,axis=1))/2 if model['field'] is None else stage_q(field_data(d,model['field'],parts),model['groups'],dense(model['hist'],model['field']))
    return q
def summarize(q,records):
    loss=-np.log2(q);docs=np.array([r[0] for r in records]);ids=sorted(chain.B);db=np.array([loss[docs==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    draw=np.random.default_rng(12601).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_PARTIAL_OUTPUT_GROUP_GAIN' if gate else 'NO_GAIN_IN_PARTIAL_OUTPUT_MERGE_SCOPE','models':NAMES,'bpc':bpc.tolist(),'bits':loss.sum(axis=0).tolist(),
        'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(records),'primary':PRIMARY,'references':REFS,'equivalent_JAMO_reference_excluded':18,'strongest_doc_ci':ci,'quality_gate':gate,
        'native_exclusive_quality_proven':False,'independent_final_test':False,'R_doc_excluded':False,'full_OOF':False,'new_parent_fits':0,'stage2_percent':83,'goal_percent':0}
def fixtures():
    out={}
    for mode in FIELDS+['NULL']:
        records=[];sources=[]
        for doc in range(6):
            for s in range(4):
                for i in range(128):
                    alt=(i%8==0 if s<2 else i%8!=0) if mode!='NULL' else bool(i%2)
                    y=0xac00+(588 if mode in ('C','NULL') else 28 if mode=='V' else 1)*alt
                    records.append((doc,len(records),y,(0xac00,0xac00),None,False));sources.append(s)
        d=data(records,np.array(sources),np.tile([.9/M,.9,.9/19,.9/399],(len(records),1)));pool=pooled_parts(d,glyph_tables(d,True),True)
        for f in FIELDS if mode=='NULL' else [mode]:
            birth=fit(field_data(d,f,pool));last=birth['states'][-1]['groups'];assert last==([15] if mode=='NULL' else [3,12]),(mode,f,last)
            out[mode+'_'+f]={'groups':last,'merges':birth['merges'],'pair_evaluations':len(birth['pair_evaluations'])}
    r=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)];d=data(r,np.array([0,0]),np.tile([.01,.9,.9/19,.9/399],(2,1)))
    empty=fit(field_data(d,'C',pooled_parts(d,glyph_tables(d,True),True)));assert not empty['pair_evaluations'] and empty['states'][0]['groups']==[]
    out['EMPTY']={'groups':[],'pair_evaluations':0};return out
