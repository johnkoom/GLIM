import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json,math,hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent
s=importlib.util.spec_from_file_location('b55_fixed',R/'_glim_field_substitution_input_b55_20261001/core.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c);o=c.old

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def probability(query,p,rows,target):
    keys=rows.astype(np.uint64)*np.uint64(o.RADIX)+np.asarray(target,dtype=np.uint64);ix=np.searchsorted(query,keys);assert np.all(ix<len(query));assert np.array_equal(query[ix],keys);return p[ix]
def bounds(actual,mate):
    a=actual/(actual+mate);gain=(1-np.log1p(np.expm1(1.)*a))/math.log(2);conditional=-np.log2(a)
    assert np.min(gain,initial=0)>=-1e-12 and np.all(gain<=conditional+1e-12) and np.max(gain,initial=0)<=1/math.log(2)+1e-12
    return np.maximum(gain,0.),conditional
def strata(y,pos):return dict(HAN_FIRST=pos==1,HAN_SECOND=pos==2,HAN_LATER=pos>=3,NONHAN=(pos==0)&(y!=o.EOS),EOS=y==o.EOS)
def detail(rows,covered,gains,loss,y,pos):
    result={}
    for name,take in strata(y,pos).items():
        hit=take&covered;result[name]=dict(symbols=int(take.sum()),covered=int(hit.sum()),parent_loss_bits=float(loss[take].sum()),covered_parent_loss_bits=float(loss[hit].sum()),oracle_gain_bits=float(gains[hit].sum()))
    return result
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(e['path'])==e['sha256'] for e in lock['files'])
    for folder in ('_glim_prequential_field_credit_b58_20261002','_glim_field_substitution_input_b55_20261001','_glim_pair_credit_reproducibility_b62_20261003'):
        audit=json.loads((R/folder/'AUDIT.json').read_text());assert audit['status']=='PASS' and audit['result_sha256']==sha(R/folder/'RESULT.json')
    ancestor=json.loads((R/'_glim_prequential_field_credit_b58_20261002/RESULT.json').read_text());assert ancestor['probabilities_sha256']==sha(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz')
    b62=json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text());assert b62['support_sha256']==sha(R/'_glim_pair_credit_reproducibility_b62_20261003/SUPPORT.json')
    prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());support=json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/SUPPORT.json').read_text());pool=[e for e in support if e['eligible']];assert len(pool)==44
    docfold={int(k):v for k,v in json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/RESULT.json').read_text())['document_folds'].items()}
    selection=[dict(index=e['index'],train_supported_N=sum(g['folds'][0]['N'] for g in e['groups'] if g['eligible'])) for e in pool];representative=min(selection,key=lambda e:(-e['train_supported_N'],e['index']))
    (H/'SELECTION.json').write_text(json.dumps(dict(rule='frozen docfold0 supported N desc then index asc',representative=representative,candidates=selection),indent=2),encoding='utf8')
    data,words,meta=o.dataset();rows=np.flatnonzero(np.isin(data['doc'],prior['inner_fit_doc_indices']));assert len(rows)==84822 and len(np.unique(data['doc'][rows]))==51
    arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);query=arc['query'];p=arc['PRE_RECENT'];actual=probability(query,p,rows,data['y'][rows]);loss=-np.log2(actual);book=np.asarray(o.codebooks()['TRUE'],dtype=np.uint64);codec=c.Codec(book);phi,valid=codec.source(data,rows);y=data['y'][rows];han=(y>=0xac00)&(y<=0xd7a3)
    position=np.zeros(len(rows),dtype=np.int32)
    for j,row in enumerate(rows):
        if han[j]:position[j]=position[j-1]+1 if j and data['doc'][row]==data['doc'][rows[j-1]] and han[j-1] else 1
    rawstate={name:data[name][rows] for name in ('doc','y','q','c1')};rawstate.update(rows=rows,parent=actual,run_position=position)
    union={scope:dict(covered=np.zeros(len(rows),dtype=bool),gain=np.zeros(len(rows))) for scope in ('SUPPORTED','ALL_LEGAL')};entries=[]
    for e in pool:
        program=e['program'];k=program['field'];value=np.full(len(rows),-1,dtype=int);value[han]=codec.ids[k][y[han]-0xac00];ix=np.flatnonzero(valid&np.isin(value,[program['a'],program['b']]));first,second=codec.pairs(program);mate=np.arange(11172);mate[first]=second;mate[second]=first;other=mate[y[ix]-0xac00]+0xac00;pm=probability(query,p,rows[ix],other);gain,cond=bounds(actual[ix],pm);lo,hi=c.FIELDS[k][1:3];mask=np.uint64(((1<<(hi-lo))-1)<<lo);frame=book[y[ix]-0xac00]&~mask;allowed=np.isin(frame,[g['frame'] for g in e['groups'] if g['eligible']]);scopes={}
        assert int(allowed.sum())==e['supported_N']
        for scope,take in (('SUPPORTED',allowed),('ALL_LEGAL',np.ones(len(ix),dtype=bool))):
            ii=ix[take];gg=gain[take];covered=np.zeros(len(rows),dtype=bool);covered[ii]=True;allgain=np.zeros(len(rows));allgain[ii]=gg;u=union[scope];u['covered'][ii]=True;u['gain'][ii]=np.maximum(u['gain'][ii],gg)
            scopes[scope]=dict(events=len(ii),docs=len(np.unique(data['doc'][rows[ii]])),parent_loss_bits=float(loss[ii].sum()),pair_conditional_loss_bits=float(cond[take].sum()),oracle_gain_bits=float(gg.sum()),oracle_bpc_ceiling=float(gg.sum()/len(rows)),position=detail(rows,covered,allgain,loss,y,position))
        entries.append(dict(index=e['index'],program=program,scopes=scopes));rawstate['event_'+str(e['index'])]=ix;rawstate['mate_'+str(e['index'])]=other;rawstate['allowed_'+str(e['index'])]=allowed
    unions={scope:dict(unique_events=int(u['covered'].sum()),parent_loss_bits=float(loss[u['covered']].sum()),oracle_gain_bits=float(u['gain'].sum()),oracle_bpc_ceiling=float(u['gain'].sum()/len(rows)),position=detail(rows,u['covered'],u['gain'],loss,y,position)) for scope,u in union.items()}
    rawstate.update({scope+'_gain':u['gain'] for scope,u in union.items()});np.savez(H/'ROWS.npz',**rawstate)
    total=float(loss.sum());ratio=unions['ALL_LEGAL']['oracle_gain_bits']/total;status='LIMITED_OPPORTUNITY_IN_FIXED_ROUTE' if ratio<.01 else 'OPPORTUNITY_NOT_RULED_OUT'
    out=dict(status=status,claim='exposedFIT perfect-answer one-program-per-event bounded correction opportunity; not learned/independent LM or c1/XOR information proof',serialized_symbols=len(rows),actual_text_characters=int(np.sum(y!=o.EOS)),document_EOS=int(np.sum(y==o.EOS)),documents=51,parent_PRE_loss_bits=total,parent_PRE_serialized_bpc=total/len(rows),source_valid_symbols=int(valid.sum()),source_gate='q>0 and c1 Hangul; dataset active requires >=2 prior completed words, Korean token length<=4',strata=detail(rows,np.zeros(len(rows),dtype=bool),np.zeros(len(rows)),loss,y,position),representative=representative,representative_entry=next(e for e in entries if e['index']==representative['index']),descriptive_best_ceiling_index=max(entries,key=lambda e:e['scopes']['ALL_LEGAL']['oracle_gain_bits'])['index'],union=unions,alllegal_oracle_share_of_parent_loss=ratio,entries=entries,rows_sha256=sha(H/'ROWS.npz'),selection_sha256=sha(H/'SELECTION.json'),lock_files=len(lock['files']),natural_training=False,current_input_information_or_learnability_tested=False)
    (H/'RESULT.json').write_text(json.dumps(out,indent=2),encoding='utf8');print(json.dumps({k:out[k] for k in ('status','serialized_symbols','parent_PRE_serialized_bpc','source_valid_symbols','representative','union','alllegal_oracle_share_of_parent_loss')}))
if __name__=='__main__':main()
