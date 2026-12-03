"""Whole-raw-loss source/mask calling, without expanded per-mask CSR shards."""
import math
import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import expit

class PairFeatures:
    def __init__(self,book,kind,seed=1103):
        assert kind in ('NATIVE','SHUFFLE','FREE','NO_BIT')
        self.kind=kind;self.codes=book['native58']
        self.fragments=(tuple(self.codes[i*588]>>37 for i in range(19)),tuple((self.codes[i*28]>>23)&16383 for i in range(21)),tuple(self.codes[i]&((1<<23)-1) for i in range(28)))
        self.inverse=[{v:i for i,v in enumerate(table)} for table in self.fragments]
        rng=np.random.default_rng(seed);self.shuffle=[rng.permutation(n) for n in (19,21,28)]
        self.width=4624 if kind=='FREE' else 0 if kind=='NO_BIT' else 58

    def fields(self,value):return (self.inverse[0][value>>37],self.inverse[1][(value>>23)&16383],self.inverse[2][value&((1<<23)-1)])

    def feature_code(self,value):
        if self.kind!='SHUFFLE':return value
        fields=self.fields(value);c,v,t=(int(self.shuffle[f][fields[f]]) for f in range(3))
        return self.codes[c*588+v*28+t]

    def row(self,x,a):
        if self.kind=='NO_BIT':return []
        if self.kind=='FREE':
            source=self.fields(x);target=self.fields(a);indices=[];offset=0
            for f,n in enumerate((19,21,28)):
                for g,m in enumerate((19,21,28)):
                    indices.append(offset+source[f]*m+target[g]);offset+=n*m
            assert offset==4624
            return indices
        difference=self.feature_code(x)^self.feature_code(a);indices=[]
        while difference:
            low=difference&-difference;indices.append(low.bit_length()-1);difference-=low
        return indices

    def matrix(self,pairs):
        ptr=[0];indices=[]
        for x,a in pairs:indices.extend(self.row(x,a));ptr.append(len(indices))
        return csr_matrix((np.ones(len(indices)),np.asarray(indices,dtype=np.int32),np.asarray(ptr,dtype=np.int32)),shape=(len(pairs),self.width))

def prepare(records,features,mechanism,events,constant_bits):
    pairs={};pair_index=[];ages=[];emissions=[];starts=[];groups=[];base=[]
    for group,record in enumerate(records):
        starts.append(8*len(pair_index));base.append(record['p0'])
        assert record['donors']
        for donor in record['donors']:
            pair=(donor['anchor'],record['anchor'])
            if pair not in pairs:pairs[pair]=len(pairs)
            pair_index.append(pairs[pair]);ages.append(-math.log1p(donor['age']))
            emissions.append(donor[mechanism]);groups.extend([group]*8)
    pair_array=list(pairs)
    return {'F':features.matrix(pair_array),'pair_index':np.asarray(pair_index,dtype=np.int32),'ages':np.asarray(ages),'emissions':np.asarray(emissions,dtype=float).reshape(-1,8),'starts':np.asarray(starts,dtype=np.int64),'groups':np.asarray(groups,dtype=np.int32),'base':np.asarray(base),'events':events,'constant_bits':constant_bits,'pairs':pair_array}

def parameters(data):return 8+8*data['F'].shape[1]+2

def objective(theta,data,ridge=0.):
    f=data['F'];width=f.shape[1];count=len(data['pair_index']);events=data['events']
    if not count:return data['constant_bits']/events,np.zeros_like(theta)
    bias=theta[:8];matrix=theta[8:8+8*width].reshape(width,8);distance=theta[-2];lam=float(expit(theta[-1]))
    residual=bias+(f@matrix)[data['pair_index']]+distance*data['ages'][:,None]
    score=(residual+data['ages'][:,None]).ravel();starts=data['starts'];groups=data['groups']
    maxima=np.maximum.reduceat(score,starts);unnormalized=np.exp(score-maxima[groups]);z=np.add.reduceat(unnormalized,starts)
    w=unnormalized/z[groups];emissions=data['emissions'].ravel();mean=np.add.reduceat(w*emissions,starts)
    q=(1-lam)*data['base']+lam*mean
    assert np.all(q>0) and np.all(q<=1+1e-10)
    scale=1/(math.log(2)*events)
    dscore=lam*w*(mean[groups]-emissions)/q[groups]*scale
    penalty=ridge*float(np.mean(residual**2))
    dscore=dscore.reshape(count,8)+2*ridge*residual/residual.size
    aggregate=np.zeros((f.shape[0],8));np.add.at(aggregate,data['pair_index'],dscore)
    gradient=np.r_[dscore.sum(axis=0),np.asarray(f.T@aggregate).ravel(),float(np.sum(dscore*data['ages'][:,None])),float(np.sum(lam*(1-lam)*(data['base']-mean)/q))*scale]
    loss=(data['constant_bits']-float(np.log2(q).sum()))/events+penalty
    return loss,gradient

def predictions(theta,data):
    width=data['F'].shape[1]
    residual=theta[:8]+(data['F']@theta[8:8+8*width].reshape(width,8))[data['pair_index']]+theta[-2]*data['ages'][:,None]
    score=(residual+data['ages'][:,None]).ravel();groups=data['groups'];starts=data['starts']
    exponent=np.exp(score-np.maximum.reduceat(score,starts)[groups]);weights=exponent/np.add.reduceat(exponent,starts)[groups]
    mean=np.add.reduceat(weights*data['emissions'].ravel(),starts);lam=float(expit(theta[-1]))
    return (1-lam)*data['base']+lam*mean
