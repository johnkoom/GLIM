import support as s
import numpy as np,time
from collections import Counter
start=time.perf_counter();s.verify();state=s.read();out=s.load(s.H/'RESULT.json');ev=state['ev'];N=len(ev['rows']);part=dict(np.load(s.H/'DECOMPOSITION.npz'));checked=0
# Independent Counter lookups for all EVAL rows in each layer of both parents.
for i,docs in enumerate(state['reg']['parent_docs']):
    rr=np.flatnonzero(np.isin(state['data']['doc'],docs))
    for name in ('U','c2','RECENT'):
        train=rr[state['data']['q'][rr]>=0] if name=='RECENT' else rr;addresses=np.zeros(len(train),np.uint64) if name=='U' else s.c.o.addresses(state['data'],name)[train];ct=Counter((int(a),int(y)) for a,y in zip(addresses,state['data']['y'][train]));totals=Counter(map(int,addresses));query=np.zeros(N,np.uint64) if name=='U' else s.c.o.addresses(state['data'],name)[ev['rows']];counts=np.fromiter((ct[int(a),int(y)] for a,y in zip(query,ev['y'])),int,N);supports=np.fromiter((totals[int(a)] for a in query),int,N);assert np.array_equal(counts,part[name+'_target'][i]) and np.array_equal(supports,part[name+'_address'][i]);checked+=N
position=np.where(~ev['active'],0,np.where(~state['cache'][0]['han'],3,np.where(ev['q']==0,1,2)));assert np.array_equal(position,part['position'])
for name in ('U','c2','RECENT'):
    count=part[name+'_target'].sum(axis=0);address=part[name+'_address'].sum(axis=0)
    if name=='U':labels=np.where(count==0,0,np.where(count<=5,1,np.where(count<=31,2,3)));assert np.array_equal(labels,part['global_U'])
    else:
        labels=np.where(address==0,1,np.where(count==0,2,np.where(count<=5,3,4)))
        if name=='RECENT':labels=np.where(ev['active'],labels,0)
        assert np.array_equal(labels,part[name]) and np.array_equal(position*5+labels,part['position_x_'+name])
P=state['probs']['parent'];loss=-np.log2(P);gains={name:np.log2(state['probs'][name]/P) for name in s.NAMES};gains['TRUE_minus_ROOT_DIRECTED']=gains['TRUE/DIRECTED']-gains['ROOT/DIRECTED'];gains['TRUE_minus_ROOT_SWAP']=gains['TRUE/SWAP']-gains['ROOT/SWAP'];groups_checked=0
for name,value in gains.items():
    assert abs(value.sum()-out['totals'][name])<1e-8
    for family,table in out['groups'].items():
        cats=part[family];records=table[name];assert sum(r['N'] for r in records)==N
        for i,r in enumerate(records):
            take=cats==i;n=int(take.sum());total=float(value[take].sum());assert n==r['N'] and abs(total-r['gain_bits'])<1e-8 and abs(total/N-r['wholetext_delta_BPC'])<1e-12 and abs(loss[take].sum()-r['parent_loss_bits'])<1e-8
            assert r['changed_N']==int(np.sum(take&(np.abs(value)>1e-12))) and r['positive_N']==int(np.sum(take&(value>1e-12))) and r['negative_N']==int(np.sum(take&(value< -1e-12)))
            if n:assert abs(total/n-r['conditional_gain_bits'])<1e-12
            groups_checked+=1
# Independently apply both ordered operators to the three probabilities.
for name in s.NAMES:
    model=state['models'][name];f=model['field'];triple=model['triple'];indices=[state['triples'][f].index(j) for j in triple];leaf=np.zeros(N,int) if model['feature']<0 else state['books'][model['family']][ev['source'],model['feature']];both=[]
    for parent,cache in enumerate(state['cache']):
        actual=cache['p'].copy();Q=cache['fields'][f][:,indices].copy();u=s.c.GRID[s.c.PAIRS[np.asarray(model['grid_indices'])[leaf],0]];v=s.c.GRID[s.c.PAIRS[np.asarray(model['grid_indices'])[leaf],1]];steps=[(0,1,u),(1,2,v)]
        if model['order']:steps.reverse()
        for a,b,e in steps:
            amount=e*(Q[:,a]-Q[:,b]) if model['kind']=='SWAP' else e*Q[:,a].copy();Q[:,a]-=amount;Q[:,b]+=amount
        for j,role in enumerate(triple):
            take=ev['active']&cache['han']&(cache['roles'][:,f]==role);actual[take]=Q[take,j]
        assert np.allclose(actual,part[name+f'_parent{parent}_Q'],rtol=1e-12,atol=1e-15);both.append(np.log2(actual/cache['p']))
    shift=out['shift'][name];assert abs(both[0].sum()-shift['parent0_gain_bits'])<1e-8 and abs(both[1].sum()-shift['parent1_gain_bits'])<1e-8 and abs((both[0].sum()+both[1].sum())/2-shift['mean_single_parent_gain_bits'])<1e-8
    for record in shift['per_doc']:
        take=ev['doc']==record['doc'];assert abs(((both[0]+both[1])/2)[take].sum()-record['mean_single_gain_bits'])<1e-8 and abs(gains[name][take].sum()-record['mixture_gain_bits'])<1e-8
audit=dict(status='PASS',all_EVAL_parent_target_support_checks=checked,partition_summary_cells=groups_checked,parent_programs=8,all_frozen_models_unchanged=True,result_sha256=s.sha(s.H/'RESULT.json'),runtime_seconds=time.perf_counter()-start)
s.write('AUDIT.json',audit);print(audit)
