"""Sparse count-group state: exact MDL-credit MERGE/DROP and local evidence writes."""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import importlib.util,json,math,time
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;ROOT=H.parent;M=11172
sp=importlib.util.spec_from_file_location('b127_count_helpers',ROOT/'_glim_partial_output_merge_b126_20261007'/'core.py')
old=importlib.util.module_from_spec(sp);sp.loader.exec_module(old)
parent=old.parent;chain=old.chain;load=old.load;sha=old.sha;PROP=old.PROP;CONF=old.CONF
data=old.data;source=old.source;field_data=old.field_data;pooled_parts=old.pooled_parts;glyph_tables=old.glyph_tables
document_tables=old.document_tables;block_q=old.block_q;stage_tables=old.stage_tables;stage_q=old.stage_q;dense=old.dense;sparse=old.sparse;probability=old.probability
members=old.members;mapping=old.mapping;KINDS=old.KINDS;FIELDS=old.FIELDS;FI=old.FI;SIZE=old.SIZE
MODES=['M','D'];LABELS=['M_WHOLE','M_PARTIAL','D_WHOLE','D_PARTIAL']
NAMES=old.NAMES+[label+'_'+kind for kind in KINDS for label in LABELS];PRIMARY=22;REFS=[i for i in range(len(NAMES)) if i not in (22,30)]
def save(n,o):
    p=H/n;assert not p.exists(),p;p.write_text(json.dumps(o,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def verify():
    for r in load(H/'LOCK.json')['files']:assert sha(r['path'])==r['sha256'],r['path']
def description(groups):return 7+28*len(groups) if groups else 0
def fit(d,mode):
    tab=document_tables(d);seen=sorted(set(map(int,d['src'])));blocks={1<<s:tab[:,s,:].copy() for s in seen};del tab
    ix={1<<s:np.flatnonzero(d['src']==s) for s in seen};r,h,rc,rcv=d['base'].T;poollog=np.log2((r+h*np.prod(d['pooled'],axis=1))/2);logs=poollog.copy()
    for k in blocks:logs[ix[k]]=np.log2(block_q(d,blocks[k],ix[k]))
    cache={};ev=[];actions=[];states=[]
    def state():
        groups=sorted(blocks);raw=float(logs.sum());states.append({'groups':groups,'doc_excluded_score':raw,'description_bits':description(groups),'penalized_score':raw-description(groups)})
    def saving(key):return 28+(7 if key[0]==1 and len(blocks)==1 else 0)
    def calc(key):
        op,a,b=key;ids=ix[a] if op else np.concatenate([ix[a],ix[b]])
        new=poollog[ids] if op else np.log2(block_q(d,blocks[a]+blocks[b],ids));raw=float((new-logs[ids]).sum());cache[key]=raw
        ev.append({'action':'DROP' if op else 'MERGE','left':a,'right':b if not op else None,'raw_gain_bits':raw,
            'credit_bits_at_creation':raw+saving(key),'created_at_action':len(actions),'events':len(ids)})
    state();ks=sorted(blocks)
    for i,a in enumerate(ks):
        for b in ks[i+1:]:calc((0,a,b))
        if mode=='D':calc((1,a,0))
    while cache:
        key=min(cache,key=lambda k:(-round(cache[k]+saving(k),7),k));raw=cache[key];credit=raw+saving(key)
        if round(credit,7)<=0:break
        op,a,b=key;ids=ix[a] if op else np.concatenate([ix[a],ix[b]]);removed={a} if op else {a,b}
        if op:logs[ids]=poollog[ids]
        else:
            merged=a|b;table=blocks[a]+blocks[b];logs[ids]=np.log2(block_q(d,table,ids))
        saved=saving(key)
        for k in removed:del blocks[k],ix[k]
        cache={k:v for k,v in cache.items() if k[1] not in removed and (k[0] or k[2] not in removed)}
        if not op:blocks[merged]=table;ix[merged]=ids
        actions.append({'action':'DROP' if op else 'MERGE','left':a,'right':b if not op else None,'merged':merged if not op else None,
            'raw_gain_bits':raw,'description_saving_bits':saved,'penalized_gain_bits':credit});state()
        if not op:
            for k in sorted(blocks):
                if k!=merged:calc((0,*sorted((k,merged))))
            if mode=='D':calc((1,merged,0))
    assert sum(x['action']=='MERGE' for x in ev)<=729 and sum(x['action']=='DROP' for x in ev)<=55 and len(actions)<=(28 if mode=='D' else 27)
    return {'mode':mode,'field':d['field'],'states':states,'evaluations':ev,'actions':actions,'seen_sources':seen,
        'remaining_best_credit_bits':max((v+saving(k) for k,v in cache.items()),default=None)}
def confirm(g,c,paths,gpool,cpool):
    bank=[{'field':None,'groups':[]}]
    for f in FIELDS:
        for s in paths[f]['states']:
            p={'field':f,'groups':s['groups']}
            if p['groups'] and p not in bank:bank.append(p)
    nodes=sorted({(p['field'],m) for p in bank for m in p['groups']},key=lambda x:(FI[x[0]],x[1]));books={};node_records=[]
    r,h,rc,rcv=c['base'].T;q0=(r+h*np.prod(cpool,axis=1))/2
    for f,m in nodes:
        use=np.array([bool(m>>int(s)&1) for s in c['src']]);sg=int(sum(bool(m>>int(s)&1) for s in g['src']));sc=int(use.sum())
        q=stage_q(field_data(c,f,cpool),[m],stage_tables(field_data(g,f,gpool),[m]));gain=np.log2(q/q0);gain[~use]=0
        db=np.bincount(c['doc'],weights=gain,minlength=len(c['docs'])).tolist();total=float(gain.sum());penalty=28+math.log2(len(nodes)+1)
        reasons=[]
        if sg<16:reasons.append('PROP_GROUP_SUPPORT')
        if sc<16:reasons.append('CONF_GROUP_SUPPORT')
        if total<=penalty:reasons.append('NODE_GAIN_BELOW_PENALTY')
        if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
        row={'field':f,'mask':m,'support_propose':sg,'support_confirm':sc,'gain_bits':total,'doc_gain_bits':db,
            'penalty_bits':penalty,'accepted':not reasons,'rejection_reasons':reasons};books[f,m]=row;node_records.append(row)
    results={};allpaths={}
    for policy in ('WHOLE','PARTIAL'):
        records=[]
        for p in bank:
            f=p['field'];groups=[m for m in p['groups'] if policy=='WHOLE' or books[f,m]['accepted']]
            if not groups:f=None
            ns=[books[f,m] for m in groups];total=sum(n['gain_bits'] for n in ns);db=[sum(n['doc_gain_bits'][i] for n in ns) for i in range(len(c['docs']))]
            desc=description(groups);penalty=desc+math.log2(len(bank)+1);reasons=[]
            if not groups:reasons.append('NONE')
            else:
                if min(n['support_propose'] for n in ns)<16:reasons.append('PROP_GROUP_SUPPORT')
                if min(n['support_confirm'] for n in ns)<16:reasons.append('CONF_GROUP_SUPPORT')
                if total<=penalty:reasons.append('GAIN_BELOW_PENALTY')
                if sum(x>0 for x in db)<4:reasons.append('DOCUMENT_SIGN_GATE')
            records.append({'proposed_field':p['field'],'proposed_groups':p['groups'],'field':f,'groups':groups,'gain_bits':total,'doc_gain_bits':db,
                'description_bits':desc,'penalty_bits':penalty,'score':total-penalty,'accepted':not reasons,'rejection_reasons':reasons})
        good=[x for x in records if x['accepted']];best=min(good,key=lambda x:(-round(x['score'],7),FI[x['field']],x['groups'])) if good else bank[0]
        results[policy]={'field':best['field'],'groups':best['groups']};allpaths[policy]=records
    return results,{'node_bank':node_records,'path_bank':allpaths,'node_count':len(nodes),'path_count':len(bank)}
def pack(field,groups):
    bits=(FI[field] if field else 3)|(len(groups)<<2)
    for i,m in enumerate(groups):bits|=int(m)<<(7+28*i)
    return bits.to_bytes((7+28*len(groups)+7)//8,'little')
def unpack(blob):
    value=int.from_bytes(blob,'little');f=value&3;k=(value>>2)&31;groups=[(value>>(7+28*i))&((1<<28)-1) for i in range(k)]
    assert len(blob)==(7+28*k+7)//8 and value>>(7+28*k)==0 and k<=28 and (f!=3 or k==0)
    return (FIELDS[f] if f!=3 else None),groups
def summarize(q,records):
    loss=-np.log2(q);did=np.array([r[0] for r in records]);ids=sorted(chain.B);db=np.array([loss[did==d].sum(axis=0) for d in ids]);bpc=loss.sum(axis=0)/len(records)
    draw=np.random.default_rng(12701).integers(0,len(ids),(2000,len(ids)));sample=db[draw].sum(axis=1);ci=np.quantile((sample[:,REFS]-sample[:,PRIMARY,None]).min(axis=1),[.025,.975]).tolist()
    gate=bool(all(bpc[i]-bpc[PRIMARY]>=.002 for i in REFS) and ci[0]>0)
    return {'status':'LIMITED_SPARSE_RELATION_WRITE_GAIN' if gate else 'NO_GAIN_IN_SPARSE_RELATION_WRITE_SCOPE','models':NAMES,'bpc':bpc.tolist(),
        'bits':loss.sum(axis=0).tolist(),'doc_bits':db.tolist(),'doc_ids':ids,'symbols':len(records),'primary':PRIMARY,'references':REFS,
        'equivalent_JAMO_reference_excluded':30,'strongest_doc_ci':ci,'quality_gate':gate,'independent_final_test':False,
        'native_exclusive_quality_proven':False,'R_doc_excluded':False,'new_parent_fits':0,'stage2_percent':83,'goal_percent':0}
def fixtures():
    out={}
    for mode in FIELDS+['NULL']:
        records=[];ss=[]
        for doc in range(6):
            for s in range(4):
                for i in range(128):
                    alt=(i%8==0 if s<2 else i%8!=0) if mode!='NULL' else bool(i%2)
                    y=0xac00+(588 if mode in ('C','NULL') else 28 if mode=='V' else 1)*alt
                    records.append((doc,len(records),y,(0xac00,0xac00),None,False));ss.append(s)
        d=data(records,np.array(ss),np.tile([.9/M,.9,.9/19,.9/399],(len(records),1)));pool=pooled_parts(d,glyph_tables(d,True),True)
        for f in FIELDS if mode=='NULL' else [mode]:
            for search in MODES:
                birth=fit(field_data(d,f,pool),search);last=birth['states'][-1]['groups']
                assert last==([] if mode=='NULL' and search=='D' else [15] if mode=='NULL' else [3,12]),(mode,f,search,last)
                if mode=='NULL' and search=='D':assert birth['actions'][-1]['description_saving_bits']==35
                out[mode+'_'+f+'_'+search]=birth
    rows=[(0,0,46,(0xac00,0xac00),None,False),(1,0,46,(0xac00,0xac00),None,False)];d=data(rows,np.array([0,0]),np.tile([.01,.9,.9/19,.9/399],(2,1)))
    empty=fit(field_data(d,'C',pooled_parts(d,glyph_tables(d,True),True)),'D');assert not empty['evaluations'] and empty['states'][0]['groups']==[]
    out['EMPTY']=empty;return out
