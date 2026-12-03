"""Direct-code frozen recurrent LM with exact or mass-pruned belief execution.

No corpus reads, model fits, or benchmark execution happen on import.
"""
import sys,math
from pathlib import Path
from collections import Counter
import numpy as np
BASE=Path(__file__).resolve().parent.parent/'_glim_online_radix_20261018'
sys.path.insert(0,str(BASE))
from model import Codec,ALPHAS
M=1112065

def sigmoid(x):
    z=math.exp(-abs(x))
    return 1/(1+z) if x>=0 else z/(1+z)

class FrozenBelief:
    def __init__(self,book,kind,saved,mode,epsilon=.001):
        assert mode in ('DENSE','EXACT_ACTIVE','PRUNE')
        assert saved['kind'] in ('NATIVE','JAMO')
        self.codec=Codec(kind,book);self.kind=kind;self.controller=saved['kind'];self.mode=mode;self.epsilon=epsilon
        self.component_values=self.codec.fragments if kind=='GLIM' else (tuple(range(19)),tuple(range(21)),tuple(range(28)))
        self.inverse_native={v:i for i,v in enumerate(book['native58'])}
        self.scalar_codes={}
        tails=[v&((1<<23)-1) for v in book['native58'][:28]]
        order={v:i for i,v in enumerate(sorted(tails))}
        self.source_for_t={value:order[tails[i]]+1 for i,value in enumerate(self.component_values[2])}
        theta=np.asarray(saved['theta'],dtype=float);width=63 if self.controller=='NATIVE' else 73
        assert theta.shape==(2+5*width,)
        self.read_bias=float(theta[0]);self.write_bias=float(theta[1+2*width]);self.gate_flags=[];self.gate_fields=[]
        offsets=(1,1+width,2+2*width,2+3*width,2+4*width)
        for offset in offsets:
            weights=theta[offset:offset+width];self.gate_flags.append(tuple(map(float,weights[-5:])))
            tables=[]
            for f,indices in enumerate(([i*588 for i in range(19)],[i*28 for i in range(21)],list(range(28)))):
                if self.controller=='JAMO':values=[float(weights[(0,19,40)[f]+i]) for i in range((19,21,28)[f])]
                else:
                    shift,width_bits=((37,21),(23,14),(0,23))[f]
                    values=[sum(float(weights[shift+b]) for b in range(width_bits) if (book['native58'][i]>>(shift+b))&1) for i in indices]
                tables.append(dict(zip(self.component_values[f],values)))
            self.gate_fields.append(tables)
        self.parents={}
        for name,table in saved['parent'].items():
            for key,(counts,total) in table.items():
                if name in ('c1','c2'):key=tuple(self.encode_scalar(v) for v in key)
                elif name=='u':key=self.convert_word(key)
                elif name=='RECENT':key=tuple(self.convert_word(w) for w in key)
                else:assert name=='U' and key==()
                values={self.encode_scalar(y):n for y,n in counts.items()}
                assert sum(values.values())==total
                nh,cs,cvs=self.marginals(values)
                self.parents[name,key]=(values,total,nh,cs,cvs)
        self.routes=[]
        for values in saved['relations']:
            counts={self.encode_scalar(y):n for y,n in values.items()};nh,cs,cvs=self.marginals(counts)
            assert sum(counts.values())==nh
            self.routes.append((counts,nh,cs,cvs))
        assert len(self.routes)==28
        self.codec_descriptor={'kind':kind,'controller':self.controller,'mode':mode,'epsilon':epsilon}
        # Conversion maps are preparation-only, not part of prediction or deployment.
        del self.inverse_native,self.scalar_codes

    def encode_scalar(self,y):
        if y in self.scalar_codes:return self.scalar_codes[y]
        if y==0x110000:value=self.codec.eos
        elif y==0x110001:value=self.codec.start
        else:value=self.codec.encode(chr(y))[0]
        self.scalar_codes[y]=value;return value

    def convert_word(self,word):
        if word is None:return None
        values=[]
        for tag,value in word:
            if tag=='U':values.append(self.encode_scalar(value));continue
            assert tag=='G'
            if self.controller=='NATIVE':ordinal=self.inverse_native[value]
            else:ordinal=value[0]*588+value[1]*28+value[2]
            values.append(self.encode_scalar(0xAC00+ordinal))
        return tuple(values)

    def marginals(self,counts):
        nh=0;cs=Counter();cvs=Counter()
        for y,n in counts.items():
            if self.codec.han(y):
                c,v,t=self.codec.fields(y);nh+=n;cs[c]+=n;cvs[c,v]+=n
        return nh,cs,cvs

    def gate_observation(self,value):
        if value is None:return tuple(flags[0] for flags in self.gate_flags)
        tag=value>>self.codec.payload
        if tag==0:
            c,v,t=self.codec.fields(value)
            return tuple(self.gate_flags[slot][1]+tables[0][c]+tables[1][v]+tables[2][t] for slot,tables in enumerate(self.gate_fields))
        category={1:4,2:2,3:3}[tag]
        return tuple(flags[category] for flags in self.gate_flags)

    def parent(self,state,y):
        p=1/M;mh=11172/M;mc=588/M;mcv=28/M;han=self.codec.han(y)
        if han:first,second,_=self.codec.fields(y)
        for key in self.codec.keys(state):
            row=self.parents.get(key)
            if row is None or not row[1]:continue
            counts,total,nh,cs,cvs=row;alpha=ALPHAS[key[0]];den=total+alpha
            p=(counts.get(y,0)+alpha*p)/den
            if han:
                mh=(nh+alpha*mh)/den;mc=(cs[first]+alpha*mc)/den;mcv=(cvs[first,second]+alpha*mcv)/den
        return p,mh,mc,mcv

    def route(self,y,marginal,source,cache,diagnostic):
        p,mh,mc,mcv=marginal
        if source==0 or not self.codec.han(y):return p
        counts,total,cs,cvs=self.routes[source-1]
        if not total:return p
        key=(y,*marginal)
        row=cache.setdefault(key,{})
        diagnostic['route_lookups']+=1
        if source in row:
            diagnostic['route_cache_hits']+=1;return row[source]
        c,v,_=self.codec.fields(y);nc=cs[c];ncv=cvs[c,v]
        pc=(nc+64*mc/mh)/(total+64);pv=(ncv+64*mcv/mc)/(nc+64)
        pt=(counts.get(y,0)+64*p/mcv)/(ncv+64)
        result=mh*pc*pv*pt;row[source]=result;diagnostic['route_computations']+=1
        return result

    def predict(self,documents):
        cache={};rows=[];probabilities=[]
        d={'route_lookups':0,'route_computations':0,'route_cache_hits':0,'dense_row_cache_hits':0,'source_support_sum':0,'source_support_max':0,
           'removed_mass_sum':0.,'removed_mass_max':0.,'prune_operations':0,'nonzero_removals':0,'support_histogram':Counter()}
        for identity,values in documents:
            parent_state=self.codec.initial();older=last=self.gate_observation(None);ps=[]
            state=np.zeros(29) if self.mode=='DENSE' else {0:1.}
            if self.mode=='DENSE':state[0]=1.
            for pos in range(len(values)):
                read=sigmoid(self.read_bias+last[0]+older[1])
                y=values[pos];marginal=self.parent(parent_state,y);p=marginal[0]
                if self.mode=='DENSE':
                    # Exact dense control receives a full-row cache as well as per-route cache.
                    fullkey=('DENSE',y,*marginal)
                    if fullkey not in cache:
                        cache[fullkey]=np.asarray([self.route(y,marginal,s,cache,d) for s in range(29)])
                    else:d['dense_row_cache_hits']+=1
                    emitted=read*p+(1-read)*cache[fullkey]
                    q=float(state@emitted);posterior=state*emitted/q
                    support=int(np.count_nonzero(state))
                else:
                    emitted={s:read*p+(1-read)*self.route(y,marginal,s,cache,d) for s in state}
                    q=math.fsum(state[s]*emitted[s] for s in state)
                    posterior={s:state[s]*emitted[s]/q for s in state}
                    support=len(state)
                assert 0<q<=1
                ps.append(q);d['source_support_sum']+=support;d['source_support_max']=max(d['source_support_max'],support)
                d['support_histogram'][support]+=1
                observed=self.gate_observation(y)
                if self.codec.han(y):
                    write=sigmoid(self.write_bias+observed[2]+last[3]+older[4]);source=self.source_for_t[self.codec.fields(y)[2]]
                    if self.mode=='DENSE':posterior*=1-write;posterior[source]+=write
                    else:
                        posterior={s:(1-write)*v for s,v in posterior.items() if v>0}
                        posterior[source]=posterior.get(source,0)+write
                        if self.mode=='PRUNE':
                            d['prune_operations']+=1;ranked=sorted(posterior,key=lambda s:(-posterior[s],s));keep=[];mass=0.
                            total=math.fsum(posterior.values())
                            for s in ranked:
                                keep.append(s);mass+=posterior[s]
                                if mass>=total*(1-self.epsilon):break
                            removed=math.fsum(v for s,v in posterior.items() if s not in keep)
                            if removed>0:
                                posterior={s:posterior[s]/mass for s in keep};d['nonzero_removals']+=1
                            d['removed_mass_sum']+=removed;d['removed_mass_max']=max(d['removed_mass_max'],removed)
                state=posterior
                assert abs(float(sum(state) if self.mode=='DENSE' else math.fsum(state.values()))-1)<1e-9
                older,last=last,observed;parent_state=self.codec.advance(parent_state,y)
            rows.append({'id':identity,'events':len(values),'bits':math.fsum(-math.log2(p) for p in ps)});probabilities.extend(ps)
        d['support_histogram']=dict(d['support_histogram']);d['cache_entries']=len(cache)
        return rows,probabilities,d
