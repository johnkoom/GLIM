"""Generic full-document reverse learner. No corpus reads or training on import."""
import math
import numpy as np

WIDTHS={'NATIVE':63,'JAMO':73,'INTEGER':19,'PACKED_BITS':20,'INTEGER_NATIVE_LANGUAGE':63,'PACKED_NATIVE_LANGUAGE':63}

class ObservationLanguage:
    def __init__(self,kind,codebook):
        if kind not in WIDTHS:raise ValueError('LANGUAGE')
        self.kind=kind;self.width=WIDTHS[kind]
        self.codes=tuple(codebook['native58'])
        self.ordinal={code:i for i,code in enumerate(self.codes)}
        if len(self.codes)!=11172 or len(self.ordinal)!=11172:raise ValueError('CODEC')

    def positions(self,atom):
        if atom is None:category=0
        elif type(atom)==int or isinstance(atom,tuple) and atom[0] in ('I','P','J'):
            category=1
            if type(atom)==int:
                if atom not in self.ordinal:raise ValueError('UNKNOWN_GLYPH')
                i=self.ordinal[atom]
            elif atom[0]=='I':i=atom[1]
            elif atom[0]=='P':i=(atom[1]>>10)*588+((atom[1]>>5)&31)*28+(atom[1]&31)
            else:i=atom[1]*588+atom[2]*28+atom[3]
            if type(i)!=int or not 0<=i<11172:raise ValueError('GLYPH_RANGE')
            if self.kind=='JAMO':return (i//588,19+i//28%21,40+i%28,69)
            if self.kind=='INTEGER':value=i
            elif self.kind=='PACKED_BITS':value=(i//588<<10)|(i//28%21<<5)|(i%28)
            elif self.kind=='INTEGER_NATIVE_LANGUAGE':value=self.codes[i]
            elif self.kind=='PACKED_NATIVE_LANGUAGE':
                packed=(i//588<<10)|(i//28%21<<5)|(i%28)
                index=(packed>>10)*588+((packed>>5)&31)*28+(packed&31)
                value=self.codes[index]
            else:value=self.codes[i]
            positions=[]
            while value:
                low=value&-value;positions.append(low.bit_length()-1);value-=low
            return tuple(positions+[self.width-5+category])
        elif atom==('EOS',):category=3
        elif isinstance(atom,tuple) and atom[0]=='U':category=2 if chr(atom[1]).isspace() else 4
        else:raise ValueError('OBSERVATION')
        return (self.width-5+category,)

def transcode_records(records,language):
    """Explicit reversible observation buffers; measure this preparation cost."""
    result=[]
    for atom,source,parent,routes in records:
        if type(atom)==int:
            i=language.ordinal[atom]
            if language.kind in ('INTEGER','INTEGER_NATIVE_LANGUAGE'):atom=('I',i)
            elif language.kind in ('PACKED_BITS','PACKED_NATIVE_LANGUAGE'):atom=('P',(i//588<<10)|(i//28%21<<5)|(i%28))
            elif language.kind=='JAMO':atom=('J',i//588,i//28%21,i%28)
        result.append((atom,source,parent,routes))
    return result

def compile_document(records,language):
    if not records or records[-1][0]!=('EOS',) or any(r[0]==('EOS',) for r in records[:-1]):raise ValueError('WHOLE_DOCUMENT_REQUIRED')
    if len(records)>4001:raise ValueError('REGISTERED_DOCUMENT_SIZE')
    w=language.width;read_size=1+2*w;p=2+5*w;n=len(records)
    rows=[];cols=[];parents=[];routes=[];sources=[];older=last=None
    for t,(atom,source,parent,legal) in enumerate(records):
        values=np.asarray(legal,dtype=np.float64)
        if values.shape!=(29,) or not np.isfinite(values).all() or np.any(values<=0) or np.any(values>1) or values[0]!=parent:raise ValueError('LEGAL_ROUTES')
        if source is None and np.any(values!=parent):raise ValueError('NONHAN')
        if source is not None and (type(source)!=int or not 0<=source<28):raise ValueError('SOURCE')
        past=language.positions(last);past2=language.positions(older);current=language.positions(atom)
        read=[0]+[1+j for j in past]+[1+w+j for j in past2]
        write=[read_size]+[read_size+1+j for j in current]+[read_size+1+w+j for j in past]+[read_size+1+2*w+j for j in past2]
        rows.extend([t]*len(read));cols.extend(read);rows.extend([n+t]*len(write));cols.extend(write)
        parents.append(parent);routes.append(values);sources.append(-1 if source is None else source)
        older,last=last,atom
    result={'events':n,'rows':np.asarray(rows,dtype=np.int32),'cols':np.asarray(cols,dtype=np.int32),'parent':np.asarray(parents),'routes':np.asarray(routes),'source':np.asarray(sources,dtype=np.int8),'parameters':p,'read_size':read_size}
    if np.any(result['cols']>=p):raise ValueError('COLUMN_RANGE')
    for a in result.values():
        if isinstance(a,np.ndarray):a.setflags(write=False)
    return result

class StreamingObjective:
    def __init__(self,documents,parameters,ridge=.001,backend='SPARSE',learn_write=True,checkpoint=lambda:None):
        if not documents or backend not in ('SPARSE','DENSE'):raise ValueError('OBJECTIVE')
        self.documents=documents;self.parameters=parameters;self.theta=np.zeros(parameters);self.ridge=ridge;self.backend=backend
        self.learn_write=learn_write;self.checkpoint=checkpoint
        if any(d['parameters']!=parameters for d in documents):raise ValueError('PARAMETERS')

    def evaluate(self,derivatives=True):
        gradient=np.zeros(self.parameters) if derivatives else None;bits=0.;events=0;doc_losses=[]
        for d in self.documents:
            self.checkpoint()
            n=d['events'];rows=d['rows'];cols=d['cols']
            if self.backend=='DENSE':
                # A full feature-matrix reference; no weak unshared output loop.
                matrix=np.zeros((2*n,self.parameters));matrix[rows,cols]=1.
                logits=matrix@self.theta
            else:logits=np.bincount(rows,weights=self.theta[cols],minlength=2*n)
            e=np.exp(-np.abs(logits));gates=np.where(logits>=0,1/(1+e),e/(1+e))
            read=gates[:n];write=gates[n:] if self.learn_write else np.full(n,.5)
            if np.any(gates<=0) or np.any(gates>=1):raise ValueError('SATURATION')
            emitted=read[:,None]*d['parent'][:,None]+(1-read[:,None])*d['routes']
            before=np.empty((n,29));after=np.empty((n,29));q=np.empty(n);state=np.zeros(29);state[0]=1.
            for t in range(n):
                before[t]=state;q[t]=float(state@emitted[t])
                if not 0<q[t]<=1:raise ValueError('PROBABILITY')
                after[t]=state*emitted[t]/q[t]
                state=after[t].copy()
                if d['source'][t]>=0:state*=1-write[t];state[int(d['source'][t])+1]+=write[t]
                if abs(float(state.sum())-1)>1e-10:raise ValueError('STATE')
            raw=float(-np.log2(q).sum());bits+=raw;events+=n;doc_losses.append(raw)
            if derivatives:
                gate_error=np.zeros(2*n);future=np.zeros(29)
                for t in range(n-1,-1,-1):
                    if d['source'][t]<0:upstream=future
                    else:
                        delta=float(future[int(d['source'][t])+1]-future@after[t])
                        if self.learn_write:gate_error[n+t]=delta*write[t]*(1-write[t])
                        upstream=(1-write[t])*future
                    adjoint=(upstream-float(upstream@after[t])-1/math.log(2))/q[t]
                    gate_error[t]=float((before[t]*adjoint)@(d['parent'][t]-d['routes'][t]))*read[t]*(1-read[t])
                    future=emitted[t]*adjoint
                    if not np.isfinite(future).all():raise ValueError('ADJOINT')
                gradient+=matrix.T@gate_error if self.backend=='DENSE' else np.bincount(cols,weights=gate_error[rows],minlength=self.parameters)
        result={'raw_bits':bits,'events':events,'document_bits':doc_losses,'truncated':False}
        if derivatives:
            result['loss_bits_plus_penalty']=bits+.5*self.ridge*float(self.theta@self.theta)
            result['gradient']=gradient+self.ridge*self.theta
            if not np.isfinite(result['gradient']).all():raise ValueError('GRADIENT')
        return result

    def loss_gradient(self):return self.evaluate(True)

class DifferenceLayer:
    """Exact lazy full-minus-held statistics; visits only queried context keys."""
    def __init__(self,full,held):self.full=full;self.held=held;self.cache={}
    def get(self,key,default=None):
        if key in self.cache:return self.cache[key]
        if key not in self.full:return default
        full,n=self.full[key];held,hn=self.held.get(key,({},0))
        if not set(held)<=set(full) or n!=sum(full.values()) or hn!=sum(held.values()):raise ValueError('SUBTRACT_SUPPORT')
        values={y:v-held.get(y,0) for y,v in full.items()}
        if any(v<0 for v in values.values()) or n<hn:raise ValueError('SUBTRACT_NEGATIVE')
        answer=({y:v for y,v in values.items() if v},n-hn);self.cache[key]=answer
        return answer

def excluded_view(full,held):
    if set(full)!=set(held):raise ValueError('LAYERS')
    return {name:DifferenceLayer(full[name],held[name]) for name in full}
