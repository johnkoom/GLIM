"""Hand-built audit counterexample; no natural LM replay or model fitting."""
import sys,time,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parent;HERE=ROOT/'_glim_distribution_memory_20261021';OUT=HERE/'output'
sys.path.insert(0,str(HERE))
from snapshots import SnapshotEngine
def main():
    start=time.perf_counter();cpu=time.process_time()
    contract=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'));book=json.loads(Path(contract['codec']).read_text(encoding='utf-8'))
    counts=Counter({ord('가'):50,ord(' '):1,0x110000:1})
    saved={'kind':'JAMO','theta':np.zeros(2+5*73),'parent':{'U':{():(counts,52)}},'relations':[Counter() for _ in range(28)]}
    engine=SnapshotEngine(book,saved)
    for y in engine.codec.encode('가 ')[:-1]:engine.observe(y)
    assert engine.eligible();snapshot=engine.begin_snapshot();space=engine.codec.encode(' ')[0]
    p0,_,query_h=engine.probability(space);full,true_h=engine.full_han();manual_h=(50+11172/1112065)/53
    assert abs(true_h-manual_h)<1e-14 and abs(query_h-11172/1112065)<1e-14
    faulty_error=float(np.max(abs(snapshot.projections[0].ravel()*query_h-full.ravel())))
    corrected_error=float(np.max(abs(snapshot.projections[0].ravel()*true_h-full.ravel())))
    assert faulty_error>.5 and corrected_error<1e-12
    docs=[json.loads(line) for line in Path(contract['documents']).read_text(encoding='utf-8').splitlines() if json.loads(line)['partition']!='TRAIN']
    placements=[]
    for d in docs[:24]:
        values=[*map(ord,d['text']),0x110000]
        for i in range(2,len(values)):
            han=lambda value:0xac00<=value<=0xd7a3
            if not han(values[i-1]) and han(values[i-2]):
                placements.append({'id':d['pageid'],'position':i,'target_is_non_han':not han(values[i])});break
    result={'status':'HAND_CONSTRUCTED_AUDIT_MASS_CONTEXT_ERROR_PROVEN','query_non_han_mass_field':query_h,'true_han_mass':true_h,'manual_han_mass':manual_h,'faulty_snapshot_comparison_error':faulty_error,'correct_mass_comparison_error':corrected_error,'natural_first24_static_placements':placements,'natural_first24_non_han_target_count':sum(r['target_is_non_han'] for r in placements),'natural_model_replays':0,'model_fits':0,'quality_claim':'NOT_VALIDATED; original composite assert did not save either maximum','source_audit_sha256':hashlib.sha256((HERE/'audit.py').read_bytes()).hexdigest(),'wall_seconds':time.perf_counter()-start,'cpu_seconds':time.process_time()-cpu}
    with (OUT/'AUDIT_POSTMORTEM.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k!='natural_first24_static_placements'}))
if __name__=='__main__':main()
