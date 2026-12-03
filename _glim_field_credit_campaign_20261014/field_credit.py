"""Exact field-factorized Native controller and its full-document credit.

This preserves the 317 Native parameters and L2; it does not substitute an
independently trained categorical controller. Observation payloads stay typed.
"""
import math
import numpy as np

class FieldPlan:
    def __init__(self,book):
        self.codes=np.asarray(book['native58'],dtype=np.uint64)
        self.shifts=(37,23,0);self.widths=(21,14,23)
        self.incidence=[];self.sorted_values=[];self.sorted_to_ordinal=[]
        for shift,width,indices in zip(self.shifts,self.widths,([588*i for i in range(19)],[28*i for i in range(21)],range(28))):
            values=(self.codes[list(indices)]>>np.uint64(shift))&np.uint64((1<<width)-1)
            bits=((values[:,None]>>np.arange(width,dtype=np.uint64))&np.uint64(1)).astype(np.float64)
            order=np.argsort(values);self.incidence.append(bits)
            self.sorted_values.append(values[order]);self.sorted_to_ordinal.append(order)
        for i,code in enumerate(self.codes):
            if int(code)!=int(self.codes[(i//588)*588]&np.uint64(((1<<21)-1)<<37)|self.codes[((i//28)%21)*28]&np.uint64(((1<<14)-1)<<23)|self.codes[i%28]&np.uint64((1<<23)-1)):
                raise ValueError('FIELD_PRODUCT')

    def compile(self,records,kind='NATIVE'):
        if kind not in ('NATIVE','INTEGER','PACKED'):raise ValueError('OBSERVATION_KIND')
        if not records or records[-1][0]!=('EOS',):raise ValueError('COMPLETE_DOCUMENT')
        payload=[];categories=[];unicode_payload=[];parents=[];routes=[];sources=[]
        for atom,source,parent,legal in records:
            if type(atom)==int:
                if kind!='NATIVE':raise ValueError('DIRECT_TYPED_INPUT_REQUIRED')
                category=1;value=atom;scalar=0
            elif isinstance(atom,tuple) and atom[0] in ('I','P'):
                if atom[0]!=('I' if kind=='INTEGER' else 'P' if kind=='PACKED' else None):raise ValueError('PHYSICAL_PAYLOAD_KIND')
                category=1;value=atom[1];scalar=0
            elif atom==('EOS',):category=3;value=0;scalar=0x110000
            elif isinstance(atom,tuple) and atom[0]=='U':
                scalar=atom[1];category=2 if chr(scalar).isspace() else 4;value=0
            else:raise ValueError('OBSERVATION')
            payload.append(value);categories.append(category);unicode_payload.append(scalar)
            parents.append(parent);routes.append(legal);sources.append(-1 if source is None else source)
        payload=np.asarray(payload,dtype=np.uint64 if kind=='NATIVE' else np.uint16)
        categories=np.asarray(categories,dtype=np.uint8);han=categories==1
        fields=np.zeros((len(records),3),dtype=np.uint8)
        if kind=='NATIVE':
            for f,(shift,width) in enumerate(zip(self.shifts,self.widths)):
                values=(payload[han]>>np.uint64(shift))&np.uint64((1<<width)-1)
                pos=np.searchsorted(self.sorted_values[f],values)
                if np.any(pos>=len(self.sorted_values[f])) or np.any(self.sorted_values[f][pos]!=values):raise ValueError('UNKNOWN_FIELD')
                fields[han,f]=self.sorted_to_ordinal[f][pos]
        elif kind=='INTEGER':
            fields[han,0]=payload[han]//588;fields[han,1]=(payload[han]//28)%21;fields[han,2]=payload[han]%28
        else:
            fields[han,0]=payload[han]>>10;fields[han,1]=(payload[han]>>5)&31;fields[han,2]=payload[han]&31
        n=len(records)
        unicode_payload=np.asarray(unicode_payload,dtype=np.uint32)
        unicode_payload[han]=0xAC00+fields[han,0].astype(np.uint32)*588+fields[han,1].astype(np.uint32)*28+fields[han,2].astype(np.uint32)
        d={'events':n,'fields':fields,'category':categories,'payload':payload,'unicode_payload':unicode_payload,
           'parent':np.asarray(parents,dtype=np.float64),'routes':np.asarray(routes,dtype=np.float64),'source':np.asarray(sources,dtype=np.int8),'kind':kind}
        if d['routes'].shape!=(n,29) or np.any(d['routes']<=0) or not np.array_equal(d['routes'][:,0],d['parent']):raise ValueError('ROUTES')
        if any(atom==('EOS',) for atom,*_ in records[:-1]):raise ValueError('INTERIOR_EOS')
        for array in d.values():
            if isinstance(array,np.ndarray):array.setflags(write=False)
        return d

    def tables(self,weights):
        return (weights[58:63],self.incidence[0]@weights[37:58],self.incidence[1]@weights[23:37],self.incidence[2]@weights[:23])

    def observe_logits(self,d,weights,tables=None):
        flags,c,v,t=self.tables(weights) if tables is None else tables
        out=flags[d['category']].copy();han=d['category']==1;f=d['fields'][han]
        out[han]+=c[f[:,0]]+v[f[:,1]]+t[f[:,2]]
        return out,flags[0]

    def accumulate(self,d,error):
        gradient=np.zeros(63);gradient[58:63]=np.bincount(d['category'],weights=error,minlength=5)
        han=d['category']==1;fields=d['fields'][han];values=error[han]
        for f,(shift,width) in enumerate(zip(self.shifts,self.widths)):
            totals=np.bincount(fields[:,f],weights=values,minlength=len(self.incidence[f]))
            gradient[shift:shift+width]=self.incidence[f].T@totals
        return gradient

class FieldObjective:
    def __init__(self,documents,plan,ridge=.001,learn_write=True,checkpoint=lambda:None):
        self.documents=documents;self.plan=plan;self.ridge=ridge;self.learn_write=learn_write;self.checkpoint=checkpoint
        self.theta=np.zeros(317);self.parameters=317

    def evaluate(self,derivatives=True):
        gradient=np.zeros(317) if derivatives else None;bits=0.;events=0;doc_losses=[]
        starts=(1,64,128,191,254)
        tables=[self.plan.tables(self.theta[start:start+63]) for start in starts]
        if derivatives:
            flag_totals=np.zeros((5,5));field_totals=[np.zeros((5,k)) for k in (19,21,28)]
        for d in self.documents:
            self.checkpoint();n=d['events']
            # A past-only slot starts with NONE, then shifts observed logits.
            arrays=[];none=[]
            for start,table in zip(starts,tables):
                a,b=self.plan.observe_logits(d,self.theta[start:start+63],table);arrays.append(a);none.append(b)
            read_logits=self.theta[0]+np.r_[none[0],arrays[0][:-1]]+np.r_[none[1],none[1],arrays[1][:-2]][:n]
            write_logits=self.theta[127]+arrays[2]+np.r_[none[3],arrays[3][:-1]]+np.r_[none[4],none[4],arrays[4][:-2]][:n]
            logits=np.r_[read_logits,write_logits];e=np.exp(-np.abs(logits));gates=np.where(logits>=0,1/(1+e),e/(1+e))
            read=gates[:n];write=gates[n:] if self.learn_write else np.full(n,.5)
            if np.any(gates<=0) or np.any(gates>=1):raise ValueError('SATURATION')
            emitted=read[:,None]*d['parent'][:,None]+(1-read[:,None])*d['routes']
            before=np.empty((n,29));after=np.empty((n,29));q=np.empty(n);state=np.zeros(29);state[0]=1.
            for pos in range(n):
                before[pos]=state;q[pos]=state@emitted[pos]
                if not 0<q[pos]<=1:raise ValueError('PROBABILITY')
                after[pos]=state*emitted[pos]/q[pos];state=after[pos].copy()
                if d['source'][pos]>=0:state*=1-write[pos];state[int(d['source'][pos])+1]+=write[pos]
                if abs(float(state.sum())-1)>1e-10:raise ValueError('STATE')
            raw=float(-np.log2(q).sum());bits+=raw;events+=n;doc_losses.append(raw)
            if derivatives:
                re=np.zeros(n);we=np.zeros(n);future=np.zeros(29)
                for pos in range(n-1,-1,-1):
                    if d['source'][pos]<0:upstream=future
                    else:
                        delta=float(future[int(d['source'][pos])+1]-future@after[pos])
                        if self.learn_write:we[pos]=delta*write[pos]*(1-write[pos])
                        upstream=(1-write[pos])*future
                    adjoint=(upstream-upstream@after[pos]-1/math.log(2))/q[pos]
                    re[pos]=(before[pos]*adjoint)@(d['parent'][pos]-d['routes'][pos])*read[pos]*(1-read[pos])
                    future=emitted[pos]*adjoint
                    if not np.isfinite(future).all():raise ValueError('ADJOINT')
                gradient[0]+=re.sum();gradient[127]+=we.sum()
                for slot,(start,err,lag) in enumerate(((1,re,1),(64,re,2),(128,we,0),(191,we,1),(254,we,2))):
                    shifted=np.r_[err[lag:],np.zeros(min(lag,n))] if lag else err
                    flag_totals[slot]+=np.bincount(d['category'],weights=shifted,minlength=5)
                    han=d['category']==1;fields=d['fields'][han];values=shifted[han]
                    for f,count in enumerate((19,21,28)):
                        field_totals[f][slot]+=np.bincount(fields[:,f],weights=values,minlength=count)
                    if lag:flag_totals[slot,0]+=err[:lag].sum()
        result={'raw_bits':bits,'events':events,'document_bits':doc_losses,'truncated':False}
        if derivatives:
            for slot,start in enumerate(starts):
                gradient[start+58:start+63]=flag_totals[slot]
                for f,(shift,width) in enumerate(zip(self.plan.shifts,self.plan.widths)):
                    gradient[start+shift:start+shift+width]=self.plan.incidence[f].T@field_totals[f][slot]
            result['loss_bits_plus_penalty']=bits+.5*self.ridge*float(self.theta@self.theta)
            result['gradient']=gradient+self.ridge*self.theta
            if not np.isfinite(result['gradient']).all():raise ValueError('GRADIENT')
        return result

    def loss_gradient(self):return self.evaluate(True)
