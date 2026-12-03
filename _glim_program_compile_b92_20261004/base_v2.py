"""B92 implementation repair: frozen setup once, like B91 cache()."""
import base as b
from base import *

class QueryReader:
    def __init__(self):
        self.model,self.lookup=b.old.b.models()
        self.D=b.p.boundary_distribution()
        self.theta=b.load(b.B91/'MODEL.json')
    def read(self,parent,state,mode,outputs,record,model_name='TRUE'):
        none,copies=b.old.b.weight_parts(self.model,self.lookup,state)
        words=sorted({w for w in outputs if w is not None})
        base=parent.query(state,words,mode)
        masses={w:float(np.logaddexp(math.log(none)+base[w],math.log(copies[w]) if copies.get(w,0)>0 else -math.inf)) for w in words}
        rest=none*math.fsum([1.,*[-math.exp(base[w]) for w in words]])+math.fsum(v for w,v in copies.items() if w not in base)
        frozen=self.theta[model_name];score={w:0. for w in words}
        for value,f in zip(frozen['theta'],frozen['columns']):
            if outputs[f] is not None:score[outputs[f]]+=value
        terms=[math.log(rest)]+[masses[w]+score[w] for w in words]
        top=max(terms);z=top+math.log(math.fsum(math.exp(v-top) for v in terms))
        copyhit=copies.get(record['w'],0.)
        ref=float(np.logaddexp(math.log(none)+record['lp'],math.log(copyhit)+math.log(self.D[int(record['d'])]) if copyhit else -math.inf))
        return {'R_word_logmass':masses,'rest':rest,'logZ':z,'target_logprob':ref+score.get(record['w'],0)-z}

def verify_repair():
    b.verify()
    for e in b.load(b.H/'REPAIR_LOCK.json')['files']:
        assert b.sha(e['path'])==e['sha256'],e['path']
