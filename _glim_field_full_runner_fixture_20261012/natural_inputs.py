"""Prepared document-excluded inputs. No corpus loading on import."""
from collections import Counter
from routes import LegalRoutes

START=0x110001;EOS=0x110000;M=1112065
LAYERS=(('U',1),('c1',16),('c2',16),('u',32),('RECENT',32))

def route_counts(documents,codec,namespace):
    counts=[Counter() for _ in range(28)]
    for doc,ys in documents:
        if not ys or ys[-1]!=EOS or EOS in ys[:-1]: raise ValueError('DOCUMENT_EOS')
        state=(START,START,(),())
        for y in ys:
            source=codec.source(state[1]);target=codec.source(y)
            # Same source opportunities as the existing B114 fixed relation.
            if state[2] and source is not None and target is not None: counts[source][y]+=1
            state=namespace['advance'](state,y)
    return [dict(c) for c in counts]

def subtract_routes(full,held):
    result=[]
    for base,remove in zip(full,held):
        if not set(remove)<=set(base): raise ValueError('ABSENT_HELD_ROUTE')
        values={y:n-remove.get(y,0) for y,n in base.items()}
        if any(v<0 for v in values.values()): raise ValueError('NEGATIVE_ROUTE_COUNT')
        result.append({y:v for y,v in values.items() if v})
    return result

class ParentMarginals:
    def __init__(self,tables,namespace,codec):
        self.tables=tables;self.ns=namespace;self.codec=codec;self.cache={}

    def evaluate(self,state,y):
        han=0xAC00<=y<=0xD7A3
        c,v,_=self.codec.fields[y-0xAC00] if han else (None,None,None)
        q=1/M;mh=11172/M;mc=588/M;mcv=28/M
        for name,alpha in LAYERS:
            if name in ('u','RECENT') and not self.ns['state_active'](state):continue
            key=self.ns['state_key'](state,name);counts,total=self.tables[name].get(key,({},0))
            if not total:continue
            identity=(name,key)
            if identity not in self.cache:
                hc=Counter();hcv=Counter();nh=0
                for scalar,n in counts.items():
                    if 0xAC00<=scalar<=0xD7A3:
                        first,second,_=self.codec.fields[scalar-0xAC00]
                        hc[first]+=n;hcv[first,second]+=n;nh+=n
                self.cache[identity]=(nh,hc,hcv)
            nh,hc,hcv=self.cache[identity];den=total+alpha
            q=(counts.get(y,0)+alpha*q)/den;mh=(nh+alpha*mh)/den
            mc=(hc[c]+alpha*mc)/den;mcv=(hcv[c,v]+alpha*mcv)/den
        return q,mh,mc,mcv

def records(documents,tables,counts,codec,namespace):
    parent=ParentMarginals(tables,namespace,codec);legal=LegalRoutes(codec,counts);output=[]
    for doc,ys in documents:
        if not ys or ys[-1]!=EOS or EOS in ys[:-1]: raise ValueError('DOCUMENT_EOS')
        state=(START,START,(),());events=[];current_sources=[];recent_sources=[];recent=None
        for y in ys:
            marginal=parent.evaluate(state,y);j=codec.source(y)
            atom=codec.codes[y-0xAC00] if j is not None else ('EOS',) if y==EOS else ('U',y)
            events.append((atom,j,marginal[0],legal.evaluate(y,marginal)))
            source=codec.source(state[1]) if state[2] else None
            current_sources.append(0 if source is None else source+1)
            recent_sources.append(0 if recent is None else recent+1)
            if j is not None:recent=j
            state=namespace['advance'](state,y)
        output.append({'doc':doc,'records':events,'current_word_sources':current_sources,'last_han_sources':recent_sources})
    return output

def prepare_training(documents,codec,namespace,count_parent,subtract_parent):
    ids=[doc for doc,ys in documents]
    if len(set(ids))!=len(ids):raise ValueError('DUPLICATE_DOC')
    full_parent=count_parent(documents,namespace);full_routes=route_counts(documents,codec,namespace)
    prepared=[]
    for doc,ys in documents:
        held=[(doc,ys)]
        parent=subtract_parent(full_parent,count_parent(held,namespace))
        relation=subtract_routes(full_routes,route_counts(held,codec,namespace))
        prepared.extend(records(held,parent,relation,codec,namespace))
    return prepared,full_parent,full_routes
