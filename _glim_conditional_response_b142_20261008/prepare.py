"""Document-excluded C offsets, using only existing A13 training documents."""
import core as c
import time
from collections import defaultdict
start=time.perf_counter();c.verify();book=c.codec();docs=c.documents(c.A)
projected,groups=c.legal_baseline()
stats={};structure={};events=[];prob=[]
for d in sorted(c.A):
    st={name:{} for name,a in c.P.LAYERS};ss={};s=(c.START,c.START,(),())
    for pos,y in enumerate(docs[d]):
        for name,a in c.P.LAYERS:
            if name in ('u','RECENT') and not c.P.state_active(s):continue
            key=c.P.state_key(s,name)
            if key not in st[name]:st[name][key]=c.np.zeros(21,dtype=c.np.int32)
            row=st[name][key];row[0]+=1
            if c.fixed.han(y):row[1]+=1;row[2+(y-0xac00)//588]+=1
        if c.fixed.active(s) and c.fixed.han(y):
            key=c.fixed.CODE[s[1]-0xac00]&c.fixed.MASK
            if key not in ss:ss[key]=c.np.zeros(20,dtype=c.np.int32)
            ss[key][0]+=1;ss[key][1+(y-0xac00)//588]+=1
        s=c.P.advance(s,y)
    stats[d]=st;structure[d]=ss
full={name:{k:c.np.array([v[1],v[2]]+[v[3].get(i,0) for i in range(19)],dtype=float) for k,v in vals.items()} for name,vals in projected.items()}
del projected
for d in sorted(c.A):
    s=(c.START,c.START,(),())
    for pos,y in enumerate(docs[d]):
        if c.eligible(s) and c.fixed.han(y):
            mh=11172*c.P.UNIFORM;mc=c.np.full(19,588*c.P.UNIFORM)
            for name,a in c.P.LAYERS:
                if name in ('u','RECENT') and not c.P.state_active(s):continue
                key=c.P.state_key(s,name);raw=full[name].get(key,c.np.zeros(21))-stats[d][name].get(key,c.np.zeros(21))
                assert min(raw)>=0
                mc=(raw[2:]+a*mc)/(raw[0]+a);mh=(raw[1]+a*mh)/(raw[0]+a)
            key=c.fixed.CODE[s[1]-0xac00]&c.fixed.MASK;t=groups.get(key)
            row=c.np.array([t['N']]+[t['C'].get(i,0) for i in range(19)],dtype=float) if t else c.np.zeros(20)
            row-=structure[d].get(key,c.np.zeros(20));assert min(row)>=0
            pp=(row[1:]+c.TAU*mc/mh)/(row[0]+c.TAU);assert min(pp)>0 and abs(pp.sum()-1)<1e-12
            source,context=c.source_context(s);events.append([d,pos,source,context,(y-0xac00)//588]);prob.append(pp)
        s=c.P.advance(s,y)
assert len(events)==7577
by=c.defaultdict(list)
for i,e in enumerate(events):by[(e[0],e[2])].append(i)
pairs=c.np.array([[ix[k],ix[k+1]] for key,ix in sorted(by.items()) for k in range(0,len(ix)-1,2)],dtype=c.np.int32)
assert len(pairs)==2899
c.np.savez_compressed(c.H/'TRAIN.npz',meta=c.np.asarray(events,dtype=c.np.int32),p0=c.np.asarray(prob),pairs=pairs)
c.save('PREP.json',{'events':len(events),'pairs':len(pairs),'A_ids':sorted(c.A),'fit_symbols':sum(map(len,docs.values())),
  'parent_exclusion':{str(d):sorted(c.A-{d}) for d in c.A},'seconds_internal':time.perf_counter()-start,
  'source_baseline':'B114 frozen A13 parent and structure; subtract every held-document count','B_events_used':0,
  'train_sha256':c.sha(c.H/'TRAIN.npz')})
c.verify();print(c.load(c.H/'PREP.json')['seconds_internal'])
