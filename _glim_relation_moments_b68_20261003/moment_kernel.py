"""Native context/candidate bit interactions; no learned character vectors."""
import math
import numpy as np

WIDTH=58
FULL=(1<<WIDTH)-1
FIELDS=((37,58),(23,37),(0,23))
COUNT_BOUND=1<<60

class RelationMoments:
    def __init__(self,field):
        if field not in (0,1,2):raise ValueError('Unknown output field')
        self.field=field;lo,hi=FIELDS[field];self.changed_mask=((1<<(hi-lo))-1)<<lo;self.output_bits=tuple(i for i in range(WIDTH) if not lo<=i<hi);self.columns={bit:i for i,bit in enumerate(self.output_bits)};d=len(self.output_bits);self.planes={}
        for name,dtype in (('G',np.float64),('H',np.float64),('N',np.int64)):
            self.planes[name]=dict(total=np.zeros(2,dtype=dtype),source=np.zeros((2,WIDTH),dtype=dtype),output=np.zeros((2,d),dtype=dtype),joint=np.zeros((2,WIDTH,d),dtype=dtype))

    @staticmethod
    def word(value):
        if not isinstance(value,int) or not 0<=value<=FULL:raise ValueError('Expected packed58 word')
        return value

    @staticmethod
    def coda(word):return int(bool(word&((1<<23)-1)))

    def write(self,source_word,output_word,residual,curvature):
        source_word=self.word(source_word);output_word=self.word(output_word)
        if not math.isfinite(residual) or abs(residual)>1 or not math.isfinite(curvature) or not 0<=curvature<=.2500000001:raise ValueError('Invalid historical residual/curvature')
        band=self.coda(source_word)
        if self.planes['N']['total'][band]>=COUNT_BOUND:raise OverflowError('Moment count bound reached')
        source=[bit for bit in range(WIDTH) if source_word>>bit&1];output=[j for j,bit in enumerate(self.output_bits) if output_word>>bit&1];address=np.ix_(source,output)
        for name,value in (('G',residual),('H',curvature),('N',1)):
            p=self.planes[name];p['total'][band]+=value;p['source'][band,source]+=value;p['output'][band,output]+=value;p['joint'][band][address]+=value

    def compose(self,other):
        if self.field!=other.field:raise ValueError('Cannot compose different output fields')
        if np.any(self.planes['N']['total']+other.planes['N']['total']>COUNT_BOUND):raise OverflowError('Composed count bound reached')
        result=RelationMoments(self.field)
        for name in self.planes:
            for part in self.planes[name]:result.planes[name][part]=self.planes[name][part]+other.planes[name][part]
        return result

    def statistics(self,source_bit,output_bit):
        if not 0<=source_bit<WIDTH or output_bit not in self.columns:raise ValueError('Output condition must be invariant under mate field')
        col=self.columns[output_bit];out={}
        for name,p in self.planes.items():
            one=p['source'][:,source_bit]+p['output'][:,col]-2*p['joint'][:,source_bit,col];out[name]=np.stack((p['total']-one,one))
        if np.any(out['N']<0):raise ArithmeticError('Negative interaction count')
        error=64*np.finfo(float).eps*max(float(self.planes['H']['total'].max()),1.)
        if float(out['H'].min()) < -error:raise ArithmeticError('Invalid interaction curvature')
        out['H']=np.maximum(out['H'],0.)
        return out

    def fit(self,source_bit,output_bit):
        s=self.statistics(source_bit,output_bit);w=np.clip(s['G']/(s['H']+.5),-1,1);return dict(**s,w=w,Q=float(np.sum(s['G']*w-.5*(s['H']+.5)*w*w)))

    def leaf(self,source_word,output_word,source_bit,output_bit):
        if not 0<=source_bit<WIDTH or output_bit not in self.columns:raise ValueError('Invalid relation bit')
        return ((self.word(source_word)>>source_bit)^(self.word(output_word)>>output_bit))&1

    def read_pair(self,p_first,p_second,source_word,first_word,second_word,source_bit,output_bit,w):
        source_word=self.word(source_word);first_word=self.word(first_word);second_word=self.word(second_word);outside=FULL^self.changed_mask
        if first_word==second_word or first_word&outside!=second_word&outside:raise ValueError('Not distinct mates in one output field')
        if p_first<0 or p_second<0 or not math.isfinite(p_first+p_second):raise ValueError('Invalid parent pair mass')
        if p_first+p_second==0:return 0.,0.
        side=self.leaf(source_word,first_word,source_bit,output_bit);assert side==self.leaf(source_word,second_word,source_bit,output_bit);theta=float(w[side,self.coda(source_word)])
        if not -1<=theta<=1:raise ValueError('Correction outside fixed bound')
        exp=math.exp(theta);den=p_first*exp+p_second;mass=p_first+p_second;return mass*p_first*exp/den,mass*p_second/den

    def payload_bytes(self):return sum(array.nbytes for p in self.planes.values() for array in p.values())
