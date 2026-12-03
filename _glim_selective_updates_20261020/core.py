"""Past-only budgeted relation learning. All output distributions use legal priors."""
import sys,math,random,copy
from pathlib import Path
from collections import Counter
BASE=Path(__file__).resolve().parent.parent/'_glim_online_radix_20261018'
sys.path.insert(0,str(BASE))
from model import Codec,LM

class Features:
    def __init__(self,codec,book,shuffle=False,seed=0):
        self.codec=codec;codes=book['native58'];positions=[]
        for start,width,number in ((0,23,3),(23,14,2),(37,21,3)):
            seen=set();selected=[]
            for bit in range(start,start+width):
                signature=bytes((v>>bit)&1 for v in codes)
                complement=bytes(1-x for x in signature)
                if len(set(signature))==1 or signature in seen or complement in seen:continue
                seen.add(signature);selected.append(bit)
                if len(selected)==number:break
            if len(selected)!=number:raise ValueError('not enough distinct field bits')
            positions.extend(selected)
        self.positions=positions
        self.table=[sum(((code>>bit)&1)<<j for j,bit in enumerate(positions)) for code in codes]
        self.shuffle=shuffle
        if shuffle:random.Random(seed+99991).shuffle(self.table)
        # Compact controls get the same predicate information via small field tables.
        self.parts=[]
        for start,width,indices in ((37,21,[i*588 for i in range(19)]),(23,14,[i*28 for i in range(21)]),(0,23,list(range(28)))):
            mask=sum(1<<j for j,b in enumerate(positions) if start<=b<start+width)
            self.parts.append(tuple(self.table[i]&mask for i in indices))
    def signature(self,code):
        if not self.codec.han(code):return None
        if self.shuffle:
            c,v,t=self.codec.fields(code)
            if self.codec.kind=='GLIM':
                # Only shuffled control needs inverse category lookup.
                return self.table[self.inverse[0][c]*588+self.inverse[1][v]*28+self.inverse[2][t]]
        if self.codec.kind=='GLIM':return sum(((code>>bit)&1)<<j for j,bit in enumerate(self.positions))
        if self.codec.kind=='INTEGER':i=code
        else:i=(code>>10)*588+((code>>5)&31)*28+(code&31)
        if self.shuffle:return self.table[i]
        c,v,t=i//588,(i//28)%21,i%28
        return self.parts[0][c]|self.parts[1][v]|self.parts[2][t]
    def setup_inverse(self):
        if self.codec.kind=='GLIM' and self.shuffle:
            cs,vs,ts=self.codec.fragments
            self.inverse=[{v:i for i,v in enumerate(part)} for part in (cs,vs,ts)]

class SelectiveLM:
    def __init__(self,kind,policy,seed,book,shuffle=False):
        assert policy in ('FULL','ADAPTIVE','UNIFORM','FROZEN','BASE')
        self.kind=kind;self.policy=policy;self.seed=seed
        self.codec=Codec(kind,book);self.features=Features(self.codec,book,shuffle,seed);self.features.setup_inverse()
        self.base=LM(self.codec,'DICT');self.rng=random.Random(seed);self.clock=0
        self.counts=[[Counter() for b in range(4)] for j in range(64)]
        self.totals=[[0]*4 for j in range(64)]
        self.reward=[[0.]*64 for g in range(4)];self.weight=[[0.]*64 for g in range(4)]
        self.last=[[-1]*64 for g in range(4)];self.observations=[[0]*64 for g in range(4)]
        self.selected=[0]*64;self.branch_observations=[[0]*4 for j in range(64)]
        self.actual_queries=0;self.actual_updates=0;self.hh_events=0;self.exploration_updates=0
        self.maximum_selection_age=0;self.minimum_propensity=1.
    def context(self,state):
        if not self.codec.han(state[0]) or not self.codec.han(state[1]):return None
        older=self.features.signature(state[0]);newer=self.features.signature(state[1])
        g=((older&1)<<1)|((newer>>1)&1)
        return g,(older,newer)
    @staticmethod
    def branch(j,signatures):return (((signatures[0]>>(j//8))&1)<<1)|((signatures[1]>>(j%8))&1)
    def scores(self,g):
        result=[]
        for j in range(64):
            age=max(0,self.clock-self.last[g][j]) if self.last[g][j]>=0 else 0
            decay=2.**(-age/4096.)
            result.append(self.reward[g][j]*decay/(16.+self.weight[g][j]*decay))
        return result
    def decide(self,state,training):
        context=self.context(state)
        if context is None or self.policy=='BASE':return None
        g,branches=context
        if not training and hasattr(self,'_evaluation_winners'):
            return g,branches,self._evaluation_winners[g],(),(),()
        scores=self.scores(g)
        available=range(8) if self.policy=='FROZEN' else range(64)
        ranked=sorted(available,key=lambda j:(-scores[j],j))
        winner=ranked[0] if scores[ranked[0]]>0 else -1
        if not training:return g,branches,winner,(),(),()
        if self.policy=='FULL':selected=list(range(64));pi=[1.]*64;explore=[]
        elif self.policy=='FROZEN':selected=list(range(8));pi=[1.]*8;explore=[]
        elif self.policy=='UNIFORM':selected=self.rng.sample(range(64),8);pi=[8/64]*8;explore=selected[:]
        else:
            greedy=ranked[:6];remaining=[j for j in range(64) if j not in greedy]
            explore=self.rng.sample(remaining,2);selected=greedy+explore;pi=[1.]*6+[2/58]*2
        return g,branches,winner,tuple(selected),tuple(pi),tuple(explore)
    def relation(self,j,b,y,prior):
        self.actual_queries+=1
        return (self.counts[j][b].get(y,0)+32*prior)/(self.totals[j][b]+32)
    def predict_observe(self,state,y,decision,training):
        prior=self.base.probability(state,y);qs={};p=prior
        if decision is not None:
            g,branches,winner,selected,propensities,explore=decision
            if winner>=0:
                qs[winner]=self.relation(winner,self.branch(winner,branches),y,prior)
                p=.5*prior+.5*qs[winner]
            if training:
                self.hh_events+=1
                for j,pi in zip(selected,propensities):
                    b=self.branch(j,branches)
                    q=qs[j] if j in qs else self.relation(j,b,y,prior)
                    gain=math.log2(q/prior)
                    age=max(0,self.clock-self.last[g][j]) if self.last[g][j]>=0 else 0
                    decay=2.**(-age/4096.)
                    self.reward[g][j]=self.reward[g][j]*decay+gain/pi
                    self.weight[g][j]=self.weight[g][j]*decay+1/pi
                    self.maximum_selection_age=max(self.maximum_selection_age,age)
                    self.minimum_propensity=min(self.minimum_propensity,pi)
                    self.last[g][j]=self.clock;self.observations[g][j]+=1;self.selected[j]+=1
                    self.counts[j][b][y]+=1;self.totals[j][b]+=1;self.branch_observations[j][b]+=1
                    self.actual_updates+=1
                self.exploration_updates+=len(explore);self.clock+=1
        if not 0<p<=1:raise AssertionError('legal observed probability')
        return p
    def train(self,documents):
        for identity,values in documents:
            state=self.codec.initial()
            for pos in range(len(values)):
                decision=self.decide(state,True) # No target parameter; RNG chosen before reading y.
                y=values[pos];self.predict_observe(state,y,decision,True)
                # Same whole-LM count update for every policy, after its prediction.
                for key in self.codec.keys(state):
                    if key not in self.base.parent:
                        self.base.parent[key]=self.base.newmap();self.base.marginals[key]=[0,Counter(),Counter()]
                    self.base.parent[key].increment(y)
                    if self.codec.han(y):self.base.margin_increment(self.base.marginals[key],self.codec.fields(y))
                if self.codec.han(y) and state[2] and self.codec.han(state[1]):
                    source=self.codec.fields(state[1])[2]
                    if source not in self.base.routes:
                        self.base.routes[source]=self.base.newmap();self.base.route_marginals[source]=[0,Counter(),Counter()]
                    self.base.routes[source].increment(y);self.base.margin_increment(self.base.route_marginals[source],self.codec.fields(y))
                state=self.codec.advance(state,y)
    def predict(self,documents):
        rows=[];probabilities=[];winner_counts=Counter();start_updates=self.actual_updates
        self._evaluation_winners={}
        for g in range(4):
            scores=self.scores(g);available=range(8) if self.policy=='FROZEN' else range(64)
            best=min(available,key=lambda j:(-scores[j],j))
            self._evaluation_winners[g]=best if scores[best]>0 else -1
        for identity,values in documents:
            state=self.codec.initial();ps=[]
            for pos in range(len(values)):
                decision=self.decide(state,False);y=values[pos]
                p=self.predict_observe(state,y,decision,False);ps.append(p)
                winner_counts[-1 if decision is None else decision[2]]+=1
                state=self.codec.advance(state,y)
            rows.append({'id':identity,'events':len(values),'bits':math.fsum(-math.log2(p) for p in ps)})
            probabilities.extend(ps)
        assert self.actual_updates==start_updates
        del self._evaluation_winners
        return rows,probabilities,dict(winner_counts)
    def diagnostics(self):
        assert all(self.totals[j][b]==sum(self.counts[j][b].values())==self.branch_observations[j][b] for j in range(64) for b in range(4))
        assert sum(self.selected)==sum(sum(x) for x in self.observations)==self.actual_updates
        if self.policy!='BASE':assert self.actual_updates==self.hh_events*(64 if self.policy=='FULL' else 8)
        return {k:getattr(self,k) for k in ('selected','observations','branch_observations','last','actual_queries','actual_updates','hh_events','exploration_updates','maximum_selection_age','minimum_propensity')}
