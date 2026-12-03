import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import json,math,hashlib,importlib.util
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;R=H.parent;RADIX=1<<21;EOS=0x110000;START=EOS+1
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def close(a,b):assert math.isclose(float(a),float(b),rel_tol=2e-11,abs_tol=2e-8),(a,b)
def probability(query,p,rows,target):
    key=rows.astype(np.uint64)*np.uint64(RADIX)+np.asarray(target,dtype=np.uint64);ix=np.searchsorted(query,key);assert np.all(ix<len(query)) and np.array_equal(query[ix],key);return p[ix]
def main():
    lock=json.loads((H/'LOCK.json').read_text());assert all(sha(e['path'])==e['sha256'] for e in lock['files']);out=json.loads((H/'RESULT.json').read_text());z=np.load(H/'ROWS.npz',allow_pickle=False);assert sha(H/'ROWS.npz')==out['rows_sha256']
    prior=json.loads((R/'_glim_joint_forks_b42_20261001/RESULT.json').read_text());rawdocs=[json.loads(line) for line in (R/'_glim_natural_source_b25_20261001/FIT.jsonl').read_text(encoding='utf8').splitlines()];want=set(prior['inner_fit_doc_indices']);expected={key:[] for key in ('rows','doc','y','q','c1','run_position')};offset=0
    for di,d in enumerate(rawdocs):
        text='\n'.join(d['forms']);completed=0;token=[];previous=START;run=0
        for ch in list(text)+[None]:
            y=EOS if ch is None else ord(ch);active=completed>=2 and len(token)<=4 and all('가'<=v<='힣' for v in token);q=len(token) if active else -1;run=run+1 if 0xac00<=y<=0xd7a3 and 0xac00<=previous<=0xd7a3 else 1 if 0xac00<=y<=0xd7a3 else 0
            if di in want:
                for key,value in zip(expected,(offset,di,y,q,previous,run)):expected[key].append(value)
            if ch is not None:
                if ch.isspace():
                    end=len(token)
                    while end and not '가'<=token[end-1]<='힣':end-=1
                    trimmed=token[:end]
                    if trimmed and all('가'<=v<='힣' for v in trimmed):completed+=1
                    token=[]
                else:token.append(ch)
                previous=y
            offset+=1
    for key,value in expected.items():assert np.array_equal(np.asarray(value),z[key]),key
    rows=z['rows'];y=z['y'];pos=z['run_position'];doc=z['doc'];valid=(z['q']>0)&(z['c1']>=0xac00)&(z['c1']<=0xd7a3);han=(y>=0xac00)&(y<=0xd7a3);glyph=np.where(han,y-0xac00,0).astype(int);roles=(glyph//588,glyph//28%21,glyph%28)
    arc=np.load(R/'_glim_prequential_field_credit_b58_20261002/PROBABILITIES.npz',allow_pickle=False);query,p=arc['query'],arc['PRE_RECENT'];actual=probability(query,p,rows,y);assert np.array_equal(actual,z['parent']);loss=-np.log2(actual);close(loss.sum(),out['parent_PRE_loss_bits']);assert len(rows)==out['serialized_symbols']==84822;assert int(np.sum(y!=EOS))==out['actual_text_characters'];assert len(want)==out['document_EOS']==51
    support=json.loads((R/'_glim_pair_credit_reproducibility_b62_20261003/SUPPORT.json').read_text());pool={e['index']:e for e in support if e['eligible']};selection=json.loads((H/'SELECTION.json').read_text());table=[dict(index=e['index'],train_supported_N=sum(g['folds'][0]['N'] for g in e['groups'] if g['eligible'])) for e in pool.values()];assert selection['candidates']==table;assert selection['representative']==min(table,key=lambda e:(-e['train_supported_N'],e['index']))==out['representative']
    spec=importlib.util.spec_from_file_location('native_encoder',R/'glim_encoder.py');encoder=importlib.util.module_from_spec(spec);spec.loader.exec_module(encoder);book=np.asarray([int(encoder.encode_syllable(chr(0xac00+i)),2) for i in range(11172)],dtype=np.uint64)
    mk=importlib.util.spec_from_file_location('b68_checked',R/'_glim_relation_moments_b68_20261003/moment_kernel.py');kernel=importlib.util.module_from_spec(mk);mk.loader.exec_module(kernel)
    merged={scope:dict(covered=np.zeros(len(rows),dtype=bool),gain=np.zeros(len(rows))) for scope in ('SUPPORTED','ALL_LEGAL')};strata=dict(HAN_FIRST=pos==1,HAN_SECOND=pos==2,HAN_LATER=pos>=3,NONHAN=(pos==0)&(y!=EOS),EOS=y==EOS);checked=0;dense=0;seen_fields=set();maximum_read_error=0.
    for entry in out['entries']:
        e=pool[entry['index']];program=e['program'];assert entry['program']==program;k=program['field'];a,b=program['a'],program['b'];stride=(588,28,1)[k];ix=np.flatnonzero(valid&han&((roles[k]==a)|(roles[k]==b)));other=(y[ix].astype(np.int64)+np.where(roles[k][ix]==a,b-a,a-b)*stride).astype(np.uint64);assert np.array_equal(ix,z['event_'+str(e['index'])]);assert np.array_equal(other,z['mate_'+str(e['index'])]);pm=probability(query,p,rows[ix],other);at=actual[ix];conditional=-np.log2(at/(at+pm));predicted=(at+pm)*at*math.e/(at*math.e+pm);gain=np.log2(predicted/at);assert np.min(gain,initial=0)>=-1e-12 and np.all(gain<=conditional+1e-12) and np.max(gain,initial=0)<=1/math.log(2)+1e-12
        lo,hi=((37,58),(23,37),(0,23))[k];mask=np.uint64(((1<<(hi-lo))-1)<<lo);frame=book[glyph[ix]]&~mask;allowed=np.isin(frame,[g['frame'] for g in e['groups'] if g['eligible']]);assert np.array_equal(allowed,z['allowed_'+str(e['index'])]);assert int(allowed.sum())==e['supported_N']
        for scope,take in (('SUPPORTED',allowed),('ALL_LEGAL',np.ones(len(ix),dtype=bool))):
            ii=ix[take];gg=gain[take];expectedgain=np.zeros(len(rows));expectedgain[ii]=gg;covered=np.zeros(len(rows),dtype=bool);covered[ii]=True;m=merged[scope];m['covered'][ii]=True;m['gain'][ii]=np.maximum(m['gain'][ii],gg);v=entry['scopes'][scope];assert len(ii)==v['events'] and len(np.unique(doc[ii]))==v['docs'];close(loss[ii].sum(),v['parent_loss_bits']);close(conditional[take].sum(),v['pair_conditional_loss_bits']);close(gg.sum(),v['oracle_gain_bits']);close(gg.sum()/len(rows),v['oracle_bpc_ceiling'])
            for name,t in strata.items():
                detail=v['position'][name];assert int(t.sum())==detail['symbols'] and int(np.sum(t&covered))==detail['covered'];close(loss[t].sum(),detail['parent_loss_bits']);close(loss[t&covered].sum(),detail['covered_parent_loss_bits']);close(expectedgain[t].sum(),detail['oracle_gain_bits'])
        if e['index']==out['representative']['index'] or k not in seen_fields:
            seen_fields.add(k);ns=sorted(set([0,len(ix)//2,len(ix)-1,int(np.argmin(at/(at+pm))),int(np.argmax(at/(at+pm)))]));model=kernel.RelationMoments(k);vbit=model.output_bits[0]
            for n in ns:
                j=int(ix[n]);target_is_first=roles[k][j]==a;first=int(y[j] if target_is_first else other[n]);second=int(other[n] if target_is_first else y[j]);pa,pb=(float(at[n]),float(pm[n])) if target_is_first else (float(pm[n]),float(at[n]));theta=1. if target_is_first else -1.;w=np.full((2,2),theta);p1,p2=model.read_pair(pa,pb,int(book[int(z['c1'][j])-0xac00]),int(book[first-0xac00]),int(book[second-0xac00]),45,vbit,w);close(p1+p2,pa+pb);computed=math.log2((p1 if target_is_first else p2)/float(at[n]));maximum_read_error=max(maximum_read_error,abs(computed-float(gain[n])));close(computed,gain[n]);base=np.full(11174,(1-pa-pb)/11172);base[first-0xac00]=pa;base[second-0xac00]=pb;after=base.copy();after[first-0xac00]=p1;after[second-0xac00]=p2;close(base.sum(),after.sum());assert np.array_equal(base[-2:],after[-2:]);dense+=1
        checked+=1
    for scope,m in merged.items():
        u=out['union'][scope];assert int(m['covered'].sum())==u['unique_events'];close(m['gain'].sum(),u['oracle_gain_bits']);assert np.max(np.abs(m['gain']-z[scope+'_gain']))<1e-12;assert all(u['oracle_gain_bits']+1e-8>=e['scopes'][scope]['oracle_gain_bits'] for e in out['entries']);close(m['gain'].sum()/len(rows),u['oracle_bpc_ceiling']);close(loss[m['covered']].sum(),u['parent_loss_bits'])
        for name,t in strata.items():
            v=u['position'][name];assert int(t.sum())==v['symbols'] and int(np.sum(t&m['covered']))==v['covered'];close(loss[t].sum(),v['parent_loss_bits']);close(loss[t&m['covered']].sum(),v['covered_parent_loss_bits']);close(m['gain'][t].sum(),v['oracle_gain_bits'])
    ratio=out['union']['ALL_LEGAL']['oracle_gain_bits']/out['parent_PRE_loss_bits'];close(ratio,out['alllegal_oracle_share_of_parent_loss']);assert out['status']==('LIMITED_OPPORTUNITY_IN_FIXED_ROUTE' if ratio<.01 else 'OPPORTUNITY_NOT_RULED_OUT')
    audit=dict(status='PASS',raw_text_rows_sourcegate_positions_EOS=True,all_programs_raw_unicode_mate_sets=checked,original_frames_subset_of_alllegal=True,all44_bounds_conditional_absolute_loss_checked=True,unique_row_maximum_union_not_sum=True,representative_train_only_N_selection=True,b68_actual_kernel_dense_legal_checks=dense,max_read_error=maximum_read_error,frozen_ancestor_hashes_reused=True,no_parent_Counter_replay=True,result_sha256=sha(H/'RESULT.json'))
    (H/'AUDIT.json').write_text(json.dumps(audit,indent=2),encoding='utf8');print(json.dumps(audit))
if __name__=='__main__':main()
