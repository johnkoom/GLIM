"""Prepared frozen legal output routes. No data loading or fitting on import."""
from collections import Counter
import math

SHIFTS=((37,21),(23,14),(0,23))

class FieldCodec:
    def __init__(self,book):
        self.codes=tuple(book['native58'])
        if len(self.codes)!=11172 or len(set(self.codes))!=11172:
            raise ValueError('CODEC_BIJECTION')
        self.fields=[tuple((code>>s)&((1<<w)-1) for s,w in SHIFTS) for code in self.codes]
        components=[set(row[f] for row in self.fields) for f in range(3)]
        if tuple(map(len,components))!=(19,21,28) or len(set(self.fields))!=11172:
            raise ValueError('LEGAL_FIELD_PRODUCT')
        self.source_index={value:i for i,value in enumerate(sorted(components[2]))}

    def source(self,scalar):
        return self.source_index[self.fields[scalar-0xAC00][2]] if 0xAC00<=scalar<=0xD7A3 else None

class LegalRoutes:
    """counts[j] is frozen output counts for source jong category j.

    point/mh/mc/mcv must be from the current frozen parent using this codec's
    target C and C,V groups. Provenance/document exclusion is caller-owned.
    """
    def __init__(self,codec,counts,tau=64):
        if len(counts)!=28 or tau<=0: raise ValueError('ROUTE_COUNTS_ARITY')
        self.codec=codec;self.counts=[];self.c=[];self.cv=[];self.n=[];self.tau=tau
        for table in counts:
            copied=dict(table);c=Counter();cv=Counter();total=0
            for y,count in copied.items():
                if type(y)!=int or not 0xAC00<=y<=0xD7A3 or type(count)!=int or count<=0:
                    raise ValueError('HAN_COUNT_CONTRACT')
                first,second,_=codec.fields[y-0xAC00]
                c[first]+=count;cv[first,second]+=count;total+=count
            self.counts.append(copied);self.c.append(c);self.cv.append(cv);self.n.append(total)

    def evaluate(self,y,parent_marginals):
        p,mh,mc,mcv=parent_marginals
        if not all(math.isfinite(v) for v in (p,mh,mc,mcv)) or not 0<p<=1 or not 0<=mh<=1:
            raise ValueError('PARENT_MARGINALS')
        if not 0xAC00<=y<=0xD7A3: return [p]*29
        if not 0<p<=mcv<=mc<=mh<=1: raise ValueError('NESTED_HAN_MARGINALS')
        first,second,_=self.codec.fields[y-0xAC00];out=[p]
        for j in range(28):
            if not self.n[j]: out.append(p);continue
            nc=self.c[j][first];ncv=self.cv[j][first,second]
            pc=(nc+self.tau*mc/mh)/(self.n[j]+self.tau)
            pv=(ncv+self.tau*mcv/mc)/(nc+self.tau)
            pt=(self.counts[j].get(y,0)+self.tau*p/mcv)/(ncv+self.tau)
            out.append(mh*pc*pv*pt)
        return out
