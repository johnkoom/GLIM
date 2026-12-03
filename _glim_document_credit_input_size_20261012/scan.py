"""Existing A13 input dimensions only; no model probabilities or fitting."""
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[name]='1'
import hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
SOURCE=ROOT/'_glim_natural_transport_b71_20261003/TRAIN_ROWS.npz'
A13={0,9,13,24,28,32,38,49,53,69,80,84,88}

def main():
    source_hash=hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    assert source_hash=='6e2d3d4eee6113afc12bc756a5811d3ea2d68f765dee2190d464d2791d7e543f'
    with np.load(SOURCE,allow_pickle=False) as z:
        labels=z['doc'];outputs=z['y']
        documents=[(d,list(map(int,outputs[labels==d]))) for d in sorted(A13)]
    digest=hashlib.sha256(json.dumps(documents,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
    assert digest=='0030ca6bbc71204db346f0b1dbc06a39abda414e0af0f44dbe6c1c7c0e4772da'
    rows=[]
    for doc,ys in documents:
        counts=Counter();state_sum=0;peak=1;over128=None;over4096=None
        for position,y in enumerate(ys):
            # Before observing y: all positive actions imply all distinct pairs,
            # both one-filled slots, EMPTY, and repeated-value diagonals reachable.
            k=len(counts);repeated=sum(v>=2 for v in counts.values())
            states=k*k+k+1+repeated
            state_sum+=states;peak=max(peak,states)
            if states>128 and over128 is None: over128=position
            if states>4096 and over4096 is None: over4096=position
            if 0xAC00<=y<=0xD7A3: counts[y]+=1
        rows.append({'doc':doc,'events':len(ys),'distinct_han':len(counts),
            'positive_softmax_peak_reachable_states':peak,'sum_pre_observation_states':state_sum,
            'first_position_over128':over128,'first_position_over4096':over4096})
    result={'verdict':'INPUT_SIZE_ONLY','source_hash':source_hash,'a13_digest':digest,
        'documents':rows,'events':sum(v['events'] for v in rows),
        'state_visits_one_dense_direction':sum(v['sum_pre_observation_states'] for v in rows),
        'all1141_directions_state_visits':1141*sum(v['sum_pre_observation_states'] for v in rows),
        'b_documents_selected':0,'fit_runs':0,'prediction_scores':0,'timing_projection':False}
    (HERE/'RESULT.json').write_text(json.dumps(result,indent=2),encoding='utf-8')

if __name__=='__main__': main()
