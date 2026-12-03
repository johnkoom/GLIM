import core as k
import numpy as np,itertools,time,math,hashlib
from collections import Counter,defaultdict
start=time.perf_counter();k.verify();s=k.inputs();reg=k.load(k.H/'REGISTRY.json');result=k.load(k.H/'RESULT.json');raw=k.load(k.H/'MODEL.json');adopt=k.load(k.H/'ADOPTED.json');matched=k.load(k.H/'MATCHED_ROOT.json');candidates=k.load(k.H/'TRAIN_CANDIDATES.json');freeze=k.load(k.H/'TRAIN_FREEZE.json')
for name,h in freeze['files'].items():assert k.sha(k.H/name)==h
maps=dict(np.load(k.H/'MATE_MAPS.npz'));mate={f:maps['field'+str(f)] for f in range(3)};tc={f:a for f,a in enumerate([dict(np.load(k.H/'TRAIN_SUPPORT_COUNTS.npz'))['field'+str(j)] for j in range(3)])};ec=[{f:a for f,a in enumerate([dict(np.load(k.H/f'EVAL_SUPPORT_COUNTS_{i}.npz'))['field'+str(j)] for j in range(3)])} for i in (0,1)];coords=np.arange(11172);roles=np.stack((coords//588,coords//28%21,coords%28),axis=1);map_checks=0
for f,labels in s['triples'].items():
    for j,label in enumerate(labels):assert np.array_equal(mate[f][:,j],coords+(label-roles[:,f])*(588,28,1)[f]);map_checks+=11172
# Independent raw c2 Counters; compare every new support value with Unicode mates.
counters=[];support_checks=0
for i,docs in enumerate(s['reg']['parent_docs']):
    rows=np.flatnonzero(np.isin(s['data']['doc'],docs));counter=Counter((int(a),int(y)) for a,y in zip(s['data']['c2'][rows],s['data']['y'][rows]));table=s['parents'][i]['c2'];decoded={(int(table.address[int(key)//k.c.o.RADIX]),int(key)%k.c.o.RADIX):int(count) for key,count in zip(table.key,table.count)};assert counter==decoded;counters.append(counter)
for archive,counts,parent,mask in [(s['train'],tc,1-i,np.isin(s['train']['doc'],s['reg']['parent_docs'][i])) for i in (0,1)]+[(s['ev'],ec[i],i,np.ones(len(s['ev']['rows']),bool)) for i in (0,1)]:
    y=archive['y'][mask];rows=archive['rows'][mask];han=(y>=0xac00)&(y<=0xd7a3);glyph=np.where(han,y-0xac00,0).astype(int);fieldroles=(glyph//588,glyph//28%21,glyph%28)
    for f,labels in s['triples'].items():
        for j,label in enumerate(labels):
            targets=y.copy();targets[han]=0xac00+glyph[han]+(label-fieldroles[f][han])*(588,28,1)[f];reference=np.fromiter((counters[parent][int(a),int(t)] for a,t in zip(s['data']['c2'][rows],targets)),int,len(rows));assert np.array_equal(reference,counts[f][mask,j]);support_checks+=len(rows)
def independent_grid(cache,counts,archive,field,triple,kind,order):
    ix=[s['triples'][field].index(v) for v in triple];P=cache['fields'][field][:,ix];Q=np.repeat(P[:,:,None],25,axis=2);u=k.GRID[k.PAIRS[:,0]][None,:];v=k.GRID[k.PAIRS[:,1]][None,:]
    if kind!='UNCOND':u=u*(counts[field][:,ix[1]]==0)[:,None];v=v*(counts[field][:,ix[2]]==0)[:,None]
    steps=[(0,1,u),(1,2,v)]
    if order:steps.reverse()
    for a,b,eta in steps:
        amount=eta*(Q[:,a,:]-Q[:,b,:]) if kind=='SWAP' else eta*Q[:,a,:].copy();Q[:,a,:]-=amount;Q[:,b,:]+=amount
    gain=np.zeros((len(P),25));affected=archive['active']&cache['han']&np.isin(cache['roles'][:,field],triple)
    for j,role in enumerate(triple):
        take=affected&(cache['roles'][:,field]==role);gain[take]=np.log(Q[take,j,:]/cache['p'][take,None])
    return gain
# Recompute all candidate raw scores, leaf maxima and fees with sequential operations.
grouped=defaultdict(list)
for record in candidates:
    base='DIRECTED' if record['kind'].startswith('SINGLE') else record['kind'];grouped[(record['field'],tuple(record['triple']),base,record['order'])].append(record)
archive=s['train'];X={f:s['books'][f][archive['source']].T.astype(float) for f in k.FAMILIES}
for a in X.values():a[:,~archive['active']]=0.
maxscore=0.;candidate_checks=0
for (field,triple,kind,order),records in grouped.items():
    g=independent_grid(s['tc'],tc,archive,field,triple,kind,order);total=g.sum(axis=0);branches={f:a@g for f,a in X.items()}
    for r in records:
        scores=total[None,:] if r['feature']<0 else np.stack((total-branches[r['family']][r['feature']],branches[r['family']][r['feature']]));columns=np.arange(25) if not r['kind'].startswith('SINGLE') else np.flatnonzero(k.PAIRS[:,1 if r['kind']=='SINGLE_E' else 0]==0);best=columns[np.argmax(scores[:,columns],axis=1)];given=r['grid_indices'];score=float(sum(scores[j,index] for j,index in enumerate(given)));optimum=float(sum(scores[j,index] for j,index in enumerate(best)));error=abs(score-r['raw_gain_nats']);maxscore=max(maxscore,error);assert error<1e-8 and optimum-score<1e-8;assert abs(r['score_nats']-(r['raw_gain_nats']-k.fee(r['kind'],r['feature'])*8*math.log(2)))<1e-9;candidate_checks+=1
for family in k.FAMILIES+('ROOT',):
    for method in k.METHODS:
        options=[k.initial(family,method)]+[r for r in candidates if r['family']==family and r['method']==method];assert raw[family+'/'+method]==max(options,key=k.key)
for family in k.FAMILIES:
    for method in k.METHODS:
        source=raw[family+'/'+method];root=raw['ROOT/'+method];expected=source if round(source['score_nats'],9)>round(root['score_nats'],9) else root;assert adopt[family+'/'+method]==expected
    source=raw[family+'/DIRECTED'];options=[k.initial('ROOT','DIRECTED')]
    if not source['identity']:options.extend(r for r in candidates if r['family']=='ROOT' and r['kind']=='DIRECTED' and r['field']==source['field'] and r['triple']==source['triple'] and r['order']==source['order'])
    assert matched[family+'/DIRECTED']==max(options,key=k.key)
models={'raw:'+name:m for name,m in raw.items()};models.update({'adopt:'+name:m for name,m in adopt.items()});models.update({'matched:'+name:m for name,m in matched.items()});packets=(k.H/'PACKETS.bin').read_bytes();manifest=k.load(k.H/'PACKET_MANIFEST.json');pred=dict(np.load(k.H/'EVAL_PROBABILITIES.npz'));P=pred['parent'];ev=s['ev'];N=len(P);maximum=0.
for name,m in models.items():
    rec=next(r for r in manifest if r['name']==name);packet=k.packet(m,s['reg']['token_labels']);assert packets[rec['offset']:rec['offset']+rec['bytes']]==packet and hashlib.sha256(packet).hexdigest()==rec['sha256'];outputs=[]
    for cache,count in zip(s['ec'],ec):
        if m['identity']:q=cache['p']
        else:
            base='DIRECTED' if m['kind'].startswith('SINGLE') else m['kind'];g=independent_grid(cache,count,ev,m['field'],m['triple'],base,m['order']);leaf=np.zeros(N,int) if m['feature']<0 else s['books'][m['family']][ev['source'],m['feature']];q=cache['p']*np.exp(g[np.arange(N),np.asarray(m['grid_indices'])[leaf]])
        outputs.append(q)
    q=(outputs[0]+outputs[1])/2;error=float(np.max(np.abs(q-pred[name])));maximum=max(maximum,error);assert error<1e-12;gain=np.log2(q/P);metric=result['metrics'][name];assert abs(gain.sum()-metric['gain_bits'])<1e-8 and abs(gain.sum()/N-metric['delta_BPC'])<1e-12
    q0=ev['active']&s['ec'][0]['han']&(ev['q']==0);inside=ev['active']&s['ec'][0]['han']&(ev['q']>0);assert abs(gain[q0].sum()-metric['q0_gain_bits'])<1e-8 and abs(gain[inside].sum()-metric['inside_gain_bits'])<1e-8 and metric['changed_N']==int(np.sum(np.abs(gain)>1e-12))
    for record in metric['per_doc']:assert abs(gain[ev['doc']==record['doc']].sum()-record['gain_bits'])<1e-8
    assert np.allclose(q[~ev['active']|~s['ec'][0]['han']],P[~ev['active']|~s['ec'][0]['han']],rtol=0,atol=1e-15)
print('all native maps/counts/candidates/adoption/packets/wholetext scores PASS',flush=True)
# Every unique selected raw/matched program, each real source leaf, both parents.
codec=k.native.Codec(k.c.o.encode_syllable);seen=set();dense_checks=0;skipped=[];maxdense=0.
for name,m in models.items():
    if m['identity']:continue
    signature=(m['family'],m['kind'],m['field'],tuple(m['triple']),m['order'],m['feature'],tuple(m['grid_indices']))
    if signature in seen:continue
    seen.add(signature);leaf=np.zeros(N,int) if m['feature']<0 else s['books'][m['family']][ev['source'],m['feature']]
    for l,grid in enumerate(m['grid_indices']):
        choices=np.flatnonzero(ev['active']&(leaf==l))
        if not len(choices):skipped.append(dict(name=name,leaf=l));continue
        pos=int(choices[0]);row=int(ev['rows'][pos]);src=int(ev['source'][pos]);rates=k.GRID[k.PAIRS[grid]]
        for i,tables in enumerate(s['parents']):
            rr=np.full(11172,row);p=k.c.predict(s['data'],rr,(0xac00+coords).astype(np.uint64),tables);eos=float(k.c.predict(s['data'],np.asarray([row]),np.asarray([k.c.o.EOS],np.uint64),tables)[0]);other=1-p.sum()-eos;assert other>=-1e-12;parent=np.r_[p,max(other,0.),eos];prior,_=tables['c2'].lookup(s['data']['c2'][rr],(0xac00+coords).astype(np.uint64));prior=np.r_[prior,0,0];graph=k.native.Graph(codec,m['field'],m['triple'],m['order'])
            if m['kind']=='SWAP':
                q=parent.copy()
                for j in ((0,1) if not m['order'] else (1,0)):
                    edge=graph.edges[j];eta=rates[j]*(prior[edge.target]==0);amount=eta*(q[edge.source]-q[edge.target]);q[edge.source]-=amount;q[edge.target]+=amount
            else:q=graph.bind(np.zeros_like(prior) if m['kind']=='UNCOND' else prior,rates).apply(parent)
            cache=dict(p=parent,roles=np.r_[roles,np.zeros((2,3),int)],han=np.r_[np.ones(11172,bool),np.zeros(2,bool)],fields={f:np.r_[p[mate[f]],np.repeat(parent[-2:,None],3,axis=1)] for f in range(3)});counts={f:np.r_[prior[mate[f]],np.zeros((2,3),int)] for f in range(3)};fake=dict(active=np.ones(11174,bool),source=np.full(11174,src));point=k.probability(m,cache,counts,fake,s);error=float(np.max(np.abs(q-point)));maxdense=max(maxdense,error);assert error<1e-12 and abs(q.sum()-parent.sum())<1e-12 and np.all(q>0);dense_checks+=1
source=raw['TRUE/DIRECTED'];root=raw['ROOT/DIRECTED'];chosen=adopt['TRUE/DIRECTED'];metrics=result['metrics'];gates=dict(TRAIN_source_adopted=not chosen['identity'] and chosen['family']=='TRUE',positive_wholetext=metrics['adopt:TRUE/DIRECTED']['gain_bits']>0,EVAL_above_globalROOT=metrics['raw:TRUE/DIRECTED']['gain_bits']>metrics['raw:ROOT/DIRECTED']['gain_bits'],EVAL_above_matchedROOT=metrics['raw:TRUE/DIRECTED']['gain_bits']>metrics['matched:TRUE/DIRECTED']['gain_bits']);assert gates==result['primary_gates'];assert result['EVAL_characters']+result['EVAL_EOS']==N and result['EVAL_EOS']==25
for name,h in freeze['files'].items():assert k.sha(k.H/name)==h
audit=dict(status='PASS',native_raw_mate_coordinates=map_checks,independent_support_count_values=support_checks,independent_all_candidate_scores=candidate_checks,max_candidate_nats_error=maxscore,all_models_scored=len(models),max_EVAL_probability_error=maximum,selected_full_Han_tail_distributions=dense_checks,unexposed_source_leaves=skipped,max_dense_point_error=maxdense,TRAIN_adoption_and_matched_ROOT_pass=True,EVAL_parent_specific_gates_and_Qmixture_pass=True,result_sha256=k.sha(k.H/'RESULT.json'),runtime_seconds=time.perf_counter()-start,scope='existing exposed development; storedP/source audits reused by hash; all new candidate scores/selection/counts checked; selected natural contexts allHan/twoaggregate tail bins, not allcontexts fullUnicode')
k.write('AUDIT.json',audit);print(audit)
