"""Readonly exact SELECT evidence for every already-learned new TRUE source/Fork."""
import hashlib,json,math
from pathlib import Path
import core
import numpy as np
HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    lock=json.loads((HERE/'COVERAGE_LOCK.json').read_text(encoding='utf8')); assert all(sha(Path(x['path']))==x['sha256'] for x in lock['files'])
    result=json.loads((HERE/'RESULT.json').read_text(encoding='utf8')); saved=json.loads((HERE/'MODEL.json').read_text(encoding='utf8')); data,words,meta=core.old.dataset(); assert meta==result['metadata']
    tr=np.flatnonzero(np.isin(data['doc'],result['inner_fit_doc_indices'])); va=np.flatnonzero(np.isin(data['doc'],result['inner_select_doc_indices'])); tr=tr[data['q'][tr]>=0]; va=va[data['q'][va]>=0]
    archive=np.load(HERE/'TABLES_INNER.npz',allow_pickle=False); tables={}
    for n in ('U','c1','c2','u','RECENT'):
        t=core.old.Table.__new__(core.old.Table)
        for field in ('address','total','key','count'): setattr(t,field,archive[n+'_'+field])
        tables[n]=t
    codec=core.codec_load(); parent=core.PrefixParent(tables,codec); pool=result['output_pool']; R=core.relations(data,tr,parent,pool); V=core.relations(data,va,parent,pool)
    features=core.program.Features(words,core.old.codebooks()); X,defs=features.get(data,tr,'TRUE'); XV,dv=features.get(data,va,'TRUE'); assert defs==saved['definitions']['TRUE_JOINT']==dv
    candidates=core.program.family(defs,'TRUE',True); assert len(candidates)==1190; entries=[]
    for ci in range(680,len(candidates)):
        fs=candidates[ci]; N,G,H=core.moments(R,core.encoded(X,fs)); coefficients=core.learned(G,H); code=core.encoded(XV,fs)
        for j in range(len(pool)):
            present=np.flatnonzero(N[:,j])
            if len(present)<2 or N[present,j].min()<512: continue
            cost=core.charge(len(present),len(candidates),len(X),len(pool)); info=V['info'][j]; gain=float(core.gains(coefficients[code[info['rows']],j],info).sum()); score=gain-saved['root_inner']['select_gain_bits']-cost
            assert saved['scans']['TRUE_JOINT']['all_ranks'][ci][j] is not None
            entries.append(dict(candidate_index=ci,query=j,features=[defs[f] for f in fs],theta=coefficients[:,j].tolist(),fit_N=N[:,j].tolist(),fit_G=G[:,j].tolist(),fit_H=H[:,j].tolist(),penalty_bits=cost,select_gain_bits=gain,score_bits=score))
    best=max(entries,key=lambda x:x['score_bits']); passed=[e for e in entries if e['score_bits']>0]; output=dict(status='PASS_READONLY_COVERAGE',evaluated_pairs=len(entries),registered_new_candidates=510,positive_pairs=len(passed),best=best,entries=entries,original_result_sha256=sha(HERE/'RESULT.json'),original_model_sha256=sha(HERE/'MODEL.json'),scope='fixed innerFIT proposals evaluated only on innerSELECT; no model or CAL/DEV mutation')
    (HERE/'COVERAGE.json').write_text(json.dumps(output,indent=2),encoding='utf8'); print(json.dumps({k:v for k,v in output.items() if k!='entries'}))
if __name__=='__main__': main()
