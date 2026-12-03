import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import sys,importlib.util,json,math,pickle,time,hashlib
from pathlib import Path
from collections import Counter,defaultdict
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix

H=Path(__file__).resolve().parent;ROOT=H.parent
B89=ROOT/'_glim_virtual_word_parent_b89_20261004'
spec=importlib.util.spec_from_file_location('b90_parent',B89/'core.py')
p=importlib.util.module_from_spec(spec);sys.modules[spec.name]=p;spec.loader.exec_module(p)
B71=p.B71;B77=p.B77;EOS=p.EOS
def load(path):return json.loads(Path(path).read_text(encoding='utf8'))
def save(name,value):(H/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def han(w):return bool(w) and all('가'<=x<='힣' for x in w)
def verify():
    lock=load(H/'LOCK.json')
    assert sha(H/'CONTRACT.md')==lock['contract_sha256']
    for e in lock['inputs']:assert sha(e['path'])==e['sha256'],e['path']
    for n,digest in lock['code'].items():assert sha(H/n)==digest,n
    for e in load(B89/'CLOSURE.json')['artifacts']:assert sha(e['path'])==e['sha256'],e['path']

def values(glyph):
    n=ord(glyph)-0xac00
    return (n//588,n//28%21,n%28)

def discover(records):
    tables={'TRUE':{},'TOKEN':{}}
    for r in records:
        target=r['w']
        if not han(target):continue
        for j,source in enumerate(r['sources']):
            if not 1<=len(source)<=16 or len(source)!=len(target):continue
            for position,idx in [('FIRST',0),('LAST',len(source)-1)]:
                if source[:idx]!=target[:idx] or source[idx+1:]!=target[idx+1:] or source[idx]==target[idx]:continue
                sv,tv=values(source[idx]),values(target[idx]);different=[k for k in range(3) if sv[k]!=tv[k]]
                if len(different)!=1:continue
                f=different[0]
                keys={'TRUE':(j,position,('CHO','JUNG','JONG')[f],sv[f],tv[f]),'TOKEN':(j,position,source[idx],target[idx])}
                for kind,key in keys.items():
                    entry=tables[kind].setdefault(key,{'count':0,'sources':set(),'docs':set(),'glyphs':set()})
                    entry['count']+=1;entry['sources'].add(source);entry['docs'].add(r['doc']);entry['glyphs'].add(source[idx])
    selected={};summary={}
    for kind,table in tables.items():
        eligible=[k for k,e in table.items() if e['count']>=2 and len(e['sources'])>=2 and len(e['docs'])>=2]
        keys=sorted(eligible,key=lambda k:(-table[k]['count'],k))[:24]
        selected[kind]=[list(k) for k in keys]
        summary[kind]={'raw_candidates':len(table),'eligible_candidates':len(eligible),'selected':[{'descriptor':list(k),'count':table[k]['count'],'source_words':sorted(table[k]['sources']),'documents':sorted(table[k]['docs']),'original_glyphs':sorted(table[k]['glyphs'])} for k in keys]}
    return selected,summary

@lru_cache(maxsize=20000)
def native(word):return p.tilt.compile_word(word)

@lru_cache(maxsize=256)
def patch(field,value):return p.tilt.field_patch(field,value)

def execute(source,program,kind):
    j,position,*rest=program
    if j>=len(source):return None
    word=source[j]
    if not 1<=len(word)<=16:return None
    idx=0 if position=='FIRST' else len(word)-1
    if kind=='TOKEN':
        old,new=rest
        return word[:idx]+new+word[idx+1:] if word[idx]==old else None
    field,old,new=rest;mask,oldpatch=patch(field,old)
    nw=native(word)
    if nw[idx]&mask!=oldpatch:return None
    mask,newpatch=patch(field,new);result=list(nw);result[idx]=(nw[idx]&~mask)|newpatch
    return p.tilt.literal(result)

def reference_execute(source,program,kind):
    j,pos,*rest=program
    if j>=len(source) or not 1<=len(source[j])<=16:return None
    w=source[j];i=0 if pos=='FIRST' else len(w)-1
    if kind=='TOKEN':
        old,new=rest
        return w[:i]+new+w[i+1:] if w[i]==old else None
    f,old,new=rest;k=('CHO','JUNG','JONG').index(f);v=list(values(w[i]))
    if v[k]!=old:return None
    v[k]=new;glyph=chr(0xac00+588*v[0]+28*v[1]+v[2]);return w[:i]+glyph+w[i+1:]

class AggregateParent(p.Parent):
    def __init__(self,tables,boundaries):
        start=time.perf_counter();super().__init__(tables);self.boundaries=boundaries
        self.terminal_index=[{name:{a:sum(c.get(d,0) for d in boundaries) for a,(c,n) in table.items()} for name,table in parent.items()} for parent in self.tables]
        self.index_seconds=time.perf_counter()-start;self.terminal_queries=0
    def terminal_one(self,state,index):
        q=len(self.boundaries)*p.UNIFORM;on=p.active(state)
        for name,alpha in p.LAYERS:
            if name in ('u','RECENT') and not on:continue
            a=p.address(state,name);c,n=self.tables[index][name].get(a,({},0))
            q=(self.terminal_index[index][name].get(a,0)+alpha*q)/(n+alpha);self.layer_lookups+=1
        return q
    def terminal(self,state,mode):
        self.terminal_queries+=1
        if mode=='CHAR_MIX':return (self.terminal_one(state,0)+self.terminal_one(state,1))/2
        return self.terminal_one(state,int(mode))
    def query(self,state,words,mode):
        nodes={'':(state,0.)};out={}
        prefixes=sorted({w[:j] for w in words for j in range(1,len(w)+1)},key=lambda x:(len(x),x))
        for prefix in prefixes:
            s,lp=nodes[prefix[:-1]];y=ord(prefix[-1]);nodes[prefix]=(p.advance(s,y),lp+math.log(self.scalar(s,y,mode)))
        for word in words:
            s,lp=nodes[word];out[word]=lp+math.log(self.terminal(s,mode))
        return out

def contexts(split):
    with np.load(B71/(split+'_ROWS.npz')) as z:ds=z['doc'];ys=z['y']
    result={}
    for doc in sorted(set(map(int,ds))):
        take=np.flatnonzero(ds==doc);state=p.State()
        for pos,row in enumerate(take):
            if not state.prefix:result[(doc,pos)]=state
            state=p.advance(state,int(ys[row]))
    return result,len(ys)

def models():
    model=next(m for m in load(B77/'MODEL.json') if m['kind']=='COUNT_ROUTE')
    lookup={tuple(k):v for k,v in zip(model['keys'],model['weights'])}
    return model,lookup

def weight_parts(model,lookup,state):
    hist=state.copy_history;key=tuple(hist.count(w) for w in hist);weight=lookup.get(key,model['global'])
    words=list(reversed(hist));none=float(weight[0]+sum(weight[len(words)+1:]))
    hits=defaultdict(float)
    for j,w in enumerate(words):hits[w]+=float(weight[j+1])
    return none,hits

def cache(split,programs,parent,model,lookup,D,known,fold):
    start=time.perf_counter();records=load(B77/(split+'_RECORDS.json'));ctx,symbols=contexts(split)
    K=8+len(programs['TRUE'])+len(programs['TOKEN']);rows=[];lm=[];words=[];ei=[];fi=[];match=[];rest=[];base=[];docs=[];newsource=[];noncopy=[];generated=[];newgenerated=[];hit_sources=set();hit_docs=set();examples=[]
    maxbase=0.;minrest=1.;jamo_error=0;active_counts=np.zeros(K,dtype=np.int64);off=8+len(programs['TRUE'])
    for row,r in enumerate(records):
        state=ctx[(int(r['doc']),int(r['pos']))];sources=list(reversed(state.copy_history));assert sources==r['sources']
        mode=1-fold[r['doc']] if split=='TRAIN' else 'CHAR_MIX'
        outputs=[sources[j] if j<len(sources) else None for j in range(8)]
        true=[]
        for kind in ('TRUE','TOKEN'):
            for prog in programs[kind]:
                out=execute(sources,prog,kind);assert out==reference_execute(sources,prog,kind)
                outputs.append(out)
                if kind=='TRUE':true.append(out)
        selected=sorted({w for w in outputs if w is not None});query=parent.query(state,selected,mode)
        none,copy=weight_parts(model,lookup,state)
        # Actual target joint is checked against the scalar virtual path, not inferred from the selected set.
        end,lp=parent.prefix(state,r['w'],mode);actual=lp+math.log(parent.scalar(end,int(r['d']),mode))
        maxbase=max(maxbase,abs(actual-r['lp']));assert abs(actual-r['lp'])<=1e-10
        hit=copy.get(r['w'],0.);ref=float(np.logaddexp(math.log(none)+actual,math.log(hit)+math.log(D[int(r['d'])]) if hit else -math.inf))
        base.append(ref);docs.append(r['doc']);newsource.append(any(s not in known for s in sources));nc=r['w'] not in sources;noncopy.append(nc)
        gen=nc and any(w==r['w'] for w in true);generated.append(gen)
        novel=[sources[prog[0]] for prog,out in zip(programs['TRUE'],true) if out==r['w'] and sources[prog[0]] not in known and nc]
        newgenerated.append(bool(novel))
        if novel:
            hit_sources.update(novel);hit_docs.add(r['doc']);examples.append({'row':row,'doc':r['doc'],'source':novel,'target':r['w']})
        p0out=math.fsum([1.,*[-math.exp(query[w]) for w in selected]])
        assert p0out>1e-12,'Base rest cancellation not certified in this contract'
        outside=none*p0out+math.fsum(v for w,v in copy.items() if w not in query);rest.append(outside);minrest=min(minrest,outside)
        ids={}
        for word in selected:
            ids[word]=len(rows);rows.append(row);words.append(word);match.append(word==r['w'])
            mass=float(np.logaddexp(math.log(none)+query[word],math.log(copy[word]) if copy.get(word,0)>0 else -math.inf));lm.append(mass)
        for feature,out in enumerate(outputs):
            if out is not None:ei.append(ids[out]);fi.append(feature);active_counts[feature]+=1
    data={'row':np.asarray(rows,dtype=np.int32),'logmass':np.asarray(lm),'word':np.asarray(words,dtype=str),'entry':np.asarray(ei,dtype=np.int32),'feature':np.asarray(fi,dtype=np.int16),'match':np.asarray(match,dtype=bool),'rest':np.asarray(rest),'base':np.asarray(base),'doc':np.asarray(docs,dtype=np.int32),'newsource':np.asarray(newsource,dtype=bool),'noncopy':np.asarray(noncopy,dtype=bool),'generated':np.asarray(generated,dtype=bool),'newgenerated':np.asarray(newgenerated,dtype=bool),'K':np.asarray(K)}
    z=data['rest']+np.bincount(data['row'],weights=np.exp(data['logmass']),minlength=len(records));assert np.max(np.abs(z-1))<1e-12
    summary={'chunks':len(records),'symbols':symbols,'entries':len(rows),'incidences':len(ei),'active_counts':active_counts.tolist(),'actual_parent_logprob_max_error':maxbase,'minimum_rest':minrest,'theta_zero_normalization_error':float(np.max(np.abs(z-1))),'newsource_positions':sum(newsource),'generated_noncopy_hits':sum(generated),'newsource_generated_noncopy_hits':sum(newgenerated),'new_generated_source_words':sorted(hit_sources),'new_generated_docs':sorted(hit_docs),'new_generated_examples':examples,'internal_seconds':time.perf_counter()-start}
    return data,summary

def unpack(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}

class Objective:
    def __init__(self,data,columns):
        self.d=data;self.columns=list(columns);self.N=len(data['base']);self.K=len(columns)
        A=csr_matrix((np.ones(len(data['entry'])),(data['entry'],data['feature'])),shape=(len(data['row']),int(data['K'])))
        self.A=A[:,columns];self.target=np.asarray(self.A.T@data['match'].astype(float)).ravel()
        self.row=data['row'];self.calls=0
    def evaluate(self,theta):
        score=np.asarray(self.A@theta).ravel();weighted=self.d['logmass']+score
        top=np.log(self.d['rest']);np.maximum.at(top,self.row,weighted)
        total=np.exp(np.log(self.d['rest'])-top)+np.bincount(self.row,weights=np.exp(weighted-top[self.row]),minlength=self.N)
        logZ=top+np.log(total)
        posterior=np.exp(weighted-logZ[self.row]);grad=np.asarray(self.A.T@posterior).ravel()-self.target+theta
        objective=float(logZ.sum()-theta@self.target+theta@theta/2);self.calls+=1
        delta=np.bincount(self.row,weights=score*self.d['match'],minlength=self.N)-logZ
        return objective,grad,delta,logZ,posterior
    def fun(self,theta):return self.evaluate(theta)[:2]

def fit(data,programs):
    nt=len(programs['TRUE']);nk=len(programs['TOKEN']);columns={'COPY_TILT':list(range(8)),'TRUE':list(range(8+nt)),'TOKEN':list(range(8))+list(range(8+nt,8+nt+nk))}
    result={};fits={}
    for name,cols in columns.items():
        obj=Objective(data,cols);res=minimize(obj.fun,np.zeros(len(cols)),jac=True,method='L-BFGS-B',options={'maxiter':200,'maxfun':1000,'ftol':1e-14,'gtol':1e-6})
        loss,grad,delta,z,post=obj.evaluate(res.x);gap=float(grad@grad/2)
        record={'theta':res.x.tolist(),'columns':cols,'objective':loss,'gradient':grad.tolist(),'gap_bound_nat':gap,'iterations':int(res.nit),'calls':obj.calls,'solver_success':bool(res.success),'message':str(res.message)}
        save('FIT_'+name+'.json',record)
        assert gap<=.01,'Uncertified optimizer; checkpoint saved before stop'
        result[name]=record;fits[name]=data['base']+delta
    return result,fits

def score(data,models):
    out={'REF':data['base']}
    for name,m in models.items():out[name]=data['base']+Objective(data,m['columns']).evaluate(np.asarray(m['theta']))[2]
    return out

def ci(data,preds,mask=None):
    ds=sorted(set(map(int,data['doc'])));mask=np.ones(len(data['doc']),dtype=bool) if mask is None else mask
    gains=np.asarray([[float(((preds['TRUE']-preds[n])/math.log(2))[mask&(data['doc']==d)].sum()) for d in ds] for n in ('REF','COPY_TILT','TOKEN')])
    rng=np.random.default_rng(9001);index=rng.integers(0,len(ds),(2000,len(ds)));boot=gains[:,index].sum(axis=2).min(axis=0)
    return np.quantile(boot,[.025,.975]).tolist()

def results(data,preds,summary,programs):
    scores={}
    for name,lp in preds.items():
        diff=(lp-preds['REF'])/math.log(2)
        scores[name]={'loss_bits':float(-lp.sum()/math.log(2)),'BPC':float(-lp.sum()/math.log(2)/summary['symbols']),'gain_vs_REF_bits':float(diff.sum())}
        for layer in ('newsource','noncopy','generated','newgenerated'):scores[name][layer+'_gain_bits']=float(diff[data[layer]].sum())
    overall=ci(data,preds);novel=ci(data,preds,data['newsource'])
    sample=len(summary['new_generated_source_words'])>=20 and len(summary['new_generated_docs'])>=8
    gates={'new_generated_sample':sample,'overall':all(scores['TRUE']['loss_bits']<scores[n]['loss_bits'] for n in ('REF','COPY_TILT','TOKEN')),'past_only_newsource':all(scores['TRUE']['newsource_gain_bits']>scores[n]['newsource_gain_bits'] for n in ('REF','COPY_TILT','TOKEN')),'overall_CI':overall[0]>0,'newsource_CI':novel[0]>0,'new_generated_hit_gain':scores['TRUE']['newgenerated_gain_bits']>scores['COPY_TILT']['newgenerated_gain_bits']}
    status='NO_SUPPORTED_PROGRAM_IN_SCOPE' if not programs['TRUE'] else 'INCONCLUSIVE_TRANSFER_SAMPLE' if not sample else 'LIMITED_NATURAL_PROGRAM_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_DYNAMIC_WORD_PROGRAM_SCOPE'
    return {'status':status,'gates':gates,'scores':scores,'overall_strongest_doc_CI_bits':overall,'newsource_strongest_doc_CI_bits':novel,'EVAL':summary,'stage2_checklist_percent':83,'goal_percent':0,'scope':'Exposed development natural observed-word program learning; no GLIM-owned quality, total cost, independent validation, or Transformer claim'}
