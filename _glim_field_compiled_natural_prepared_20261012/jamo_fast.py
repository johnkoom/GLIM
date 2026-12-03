"""Independent sparse one-hot C/V/T execution; no GLIM compiler imports."""
import math
import numpy as np

def component_slots(atom):
    if atom is None:return (68,-1,-1,-1)
    if atom==('EOS',):return (71,-1,-1,-1)
    if isinstance(atom,tuple) and len(atom)==4 and atom[0]=='J':
        _,c,v,t=atom
        if any(type(x)!=int for x in (c,v,t)) or not (0<=c<19 and 0<=v<21 and 0<=t<28):raise ValueError('JAMO_RANGE')
        return (c,19+v,40+t,69)
    if isinstance(atom,tuple) and len(atom)==2 and atom[0]=='U':
        return (70 if chr(atom[1]).isspace() else 72,-1,-1,-1)
    raise ValueError('JAMO_OBSERVATION')

def shifted(slots,offset):return [367 if v<0 else offset+v for v in slots]

def prepare_jamo(prepared):
    if not 0<len(prepared)<=13:raise ValueError('DOCUMENT_COUNT')
    documents=[]
    for doc in prepared:
        records=doc['records']
        if not records or records[-1][0]!=('EOS',) or any(r[0]==('EOS',) for r in records[:-1]):raise ValueError('DOCUMENT_EOS')
        if len(records)>4096:raise RuntimeError('EVENT_CAP_NO_TRUNCATION')
        reads=[];writes=[];parents=[];routes=[];source=[];last=older=None
        for atom,j,p,s in records:
            values=np.asarray(s,dtype=np.float64)
            if values.shape!=(29,) or not np.isfinite(values).all() or np.any(values<=0) or np.any(values>1) or values[0]!=p:raise ValueError('ROUTES')
            current=component_slots(atom);one=component_slots(last);two=component_slots(older)
            han=isinstance(atom,tuple) and len(atom)==4 and atom[0]=='J'
            if han:
                if type(j)!=int or not 0<=j<28:raise ValueError('SOURCE_RANGE')
            elif j is not None or np.any(values!=p):raise ValueError('NONHAN_PARENT')
            reads.append([0]+shifted(one,1)+shifted(two,74))
            writes.append([147]+shifted(current,148)+shifted(one,221)+shifted(two,294))
            parents.append(p);routes.append(values);source.append(-1 if j is None else j)
            older,last=last,atom
        value={'events':len(records),'read':np.asarray(reads,dtype=np.int16),
               'write':np.asarray(writes,dtype=np.int16),'parent':np.asarray(parents),
               'route':np.asarray(routes),'source':np.asarray(source,dtype=np.int8)}
        for array in value.values():
            if isinstance(array,np.ndarray):array.setflags(write=False)
        documents.append(value)
    return documents

def gate(z):
    small=np.exp(-np.abs(z))
    return np.where(z<0,small/(1+small),1/(1+small))

class FastJamoObjective:
    def __init__(self,documents,ridge=.001):
        self.documents=documents;self.ridge=ridge;self.theta=np.zeros(367)

    def loss_gradient(self):
        if self.theta.shape!=(367,) or not np.isfinite(self.theta).all():raise ValueError('PARAMETERS')
        derivative=np.zeros(367);bits=0.;events=0
        coefficients=np.concatenate((self.theta,[0.]))
        for doc in self.documents:
            n=doc['events'];read=gate(coefficients[doc['read']].sum(axis=1));write=gate(coefficients[doc['write']].sum(axis=1))
            if np.any(read<=0) or np.any(read>=1) or np.any(write<=0) or np.any(write>=1):raise ValueError('SATURATION')
            p=doc['parent'];s=doc['route'];sources=doc['source']
            emitted=read[:,None]*p[:,None]+(1-read[:,None])*s
            prior=np.empty((n,29));filtered=np.empty((n,29));normalizer=np.empty(n)
            memory=np.zeros(29);memory[0]=1.
            for k in range(n):
                prior[k]=memory;normalizer[k]=float(memory@emitted[k])
                if not 0<normalizer[k]<=1:raise ValueError('NORMALIZER')
                filtered[k]=memory*emitted[k]/normalizer[k]
                memory=filtered[k].copy()
                if sources[k]>=0:
                    memory*=1-write[k];memory[int(sources[k])+1]+=write[k]
                if abs(float(memory.sum())-1)>1e-10:raise ValueError('STATE_NORMALIZATION')
            error=np.zeros(29);read_error=np.zeros(n);write_error=np.zeros(n)
            for k in reversed(range(n)):
                upstream=error
                if sources[k]>=0:
                    write_error[k]=(float(error[int(sources[k])+1])-float(error@filtered[k]))*write[k]*(1-write[k])
                    upstream=(1-write[k])*error
                center=float(upstream@filtered[k])+1/math.log(2)
                joint_error=(upstream-center)/normalizer[k]
                read_error[k]=float((prior[k]*joint_error)@(p[k]-s[k]))*read[k]*(1-read[k])
                error=emitted[k]*joint_error
                if not np.isfinite(error).all():raise ValueError('NONFINITE_ADJOINT')
            derivative+=np.bincount(doc['read'].ravel(),weights=np.repeat(read_error,9),minlength=368)[:367]
            derivative+=np.bincount(doc['write'].ravel(),weights=np.repeat(write_error,13),minlength=368)[:367]
            bits-=float(np.log2(normalizer).sum());events+=n
        bits+=.5*self.ridge*float(self.theta@self.theta);derivative+=self.ridge*self.theta
        if not math.isfinite(bits) or not np.isfinite(derivative).all():raise ValueError('NONFINITE_RESULT')
        return {'loss_bits_plus_penalty':bits,'gradient':derivative,'events':events,'truncated':False}
