from pathlib import Path
import sys,time,random,math
ROOT=Path(__file__).resolve().parent.parent
for name in ['_glim_matched_relation_controls_20261011','_glim_indexed_joint_parent_20261012','_glim_contiguous_relation_solver_20261011']:
    sys.path.insert(0,str(ROOT/name))
from controls import *
from indexed import IndexedParent,Histogram,M,LAYERS
from contiguous import ContiguousObjective

def histogram(parent,name,key,counts):
    identity=(name,key)
    if identity not in parent.indexes:parent.indexes[identity]=Histogram(counts,parent.fields)
    return parent.indexes[identity]

def marginals(parent,state,y):
    han=0xAC00<=y<=0xD7A3
    c,v,_=parent.fields[y-0xAC00] if han else (None,None,None)
    q=1/M;mh=11172/M;mc=588/M;mcv=28/M
    for name,alpha in LAYERS:
        if name in ('u','RECENT') and not parent.ns['state_active'](state):continue
        key=parent.ns['state_key'](state,name);counts,n=parent.tables[name].get(key,({},0))
        if not n:continue
        index=histogram(parent,name,key,counts);den=n+alpha
        q=(counts.get(y,0)+alpha*q)/den;mh=(index.nh+alpha*mh)/den
        mc=(index.marginals[1].get((c,),0)+alpha*mc)/den
        mcv=(index.marginals[3].get((c,v),0)+alpha*mcv)/den
    return q,mh,mc,mcv

def relation(kind,parent,state,source,y):
    if not source:return {0:1.},0
    if kind=='HAN':
        mh=marginals(parent,state,y)[1]
        return {0:1-mh,1:mh},int(0xAC00<=y<=0xD7A3)
    mass,stencil=parent.masses(state,source[-1:] if kind=='LAST' else source)
    return mass,stencil.signature(y)

def fit_bundle(documents,book,ns,phase,iteration,checkpoint):
    permutation=list(range(11172));random.Random(20261011).shuffle(permutation)
    shuffled={'native58':[book['native58'][i] for i in permutation]}
    t=time.perf_counter();full=count_documents(documents,ns)
    phase({'stage':'full_parent_ready','seconds':time.perf_counter()-t})
    fitted={};events=sum(len(ys) for _,ys in documents)
    for kind in KINDS:
        phase({'stage':'kind_prepare_start','kind':kind});groups=[];t=time.perf_counter()
        for doc,ys in documents:
            parent_tables=subtract(full,count_documents([(doc,ys)],ns))
            parent=IndexedParent(parent_tables,ns,shuffled if kind=='SHUFFLE' else book,'JAMO' if kind=='JAMO' else 'NATIVE')
            for _,_,state,source,y in stream([(doc,ys)],ns):
                mass,mask=relation(kind,parent,state,source,y)
                groups.append({'mass':mass,'observations':{y:1},'observed_mask':{y:mask},'r_probability':{y:ns['scalar'](parent_tables,state,y)}})
            phase({'stage':'doc_groups_ready','kind':kind,'doc':doc,'rows':len(ys),'index_histograms':len(parent.indexes),'index_entries':sum(i.entry_count() for i in parent.indexes.values())})
            del parent,parent_tables
        phase({'stage':'kind_prepare_done','kind':kind,'seconds':time.perf_counter()-t,'rows':len(groups)})
        t=time.perf_counter();solution=ContiguousObjective(groups).solve(lambda state:iteration(kind,state))
        checkpoint(kind,solution);fitted[kind]=solution
        phase({'stage':'kind_fit_done','kind':kind,'seconds':time.perf_counter()-t})
        del groups
    base={'theta':fitted['NATIVE']['theta'],'solution':fitted['NATIVE'],'parent':full,'fixed':fit_fixed(documents,book,ns)}
    return {'base':dump(base),'fits':fitted,'permutation':permutation,'seed':20261011,'fit_events':events}

def fixed_probability(parent,book,fixed,state,y,cache):
    r,mh,mc,mcv=marginals(parent,state,y)
    if not state[2] or not 0xAC00<=state[1]<=0xD7A3 or not 0xAC00<=y<=0xD7A3:return r
    key=book['native58'][state[1]-0xAC00]&((1<<23)-1);counts=fixed.get(key,{})
    if not counts:return r
    if key not in cache:cache[key]=Histogram(counts,parent.fields)
    hist=cache[key];c,v,_=parent.fields[y-0xAC00]
    nc=hist.marginals[1].get((c,),0);ncv=hist.marginals[3].get((c,v),0)
    pc=(nc+64*mc/mh)/(hist.nh+64);pv=(ncv+64*mcv/mc)/(nc+64);pt=(counts.get(y,0)+64*r/mcv)/(ncv+64)
    return .5*r+.5*mh*pc*pv*pt

def score_bundle(documents,book,ns,bundle,phase=lambda row:None):
    base=restore(bundle['base']);shuffled={'native58':[book['native58'][i] for i in bundle['permutation']]}
    parents={kind:IndexedParent(base['parent'],ns,shuffled if kind=='SHUFFLE' else book,'JAMO' if kind=='JAMO' else 'NATIVE') for kind in ('NATIVE','JAMO','SHUFFLE')}
    cache={};rows=[]
    for doc,ys in documents:
        for _,pos,state,source,y in stream([(doc,ys)],ns):
            r=ns['scalar'](base['parent'],state,y)
            bits={'R':-math.log2(r),'FIXED':-math.log2(fixed_probability(parents['NATIVE'],book,base['fixed'],state,y,cache))}
            for kind in KINDS:
                parent=parents[kind] if kind in parents else parents['NATIVE']
                mass,mask=relation(kind,parent,state,source,y);theta=bundle['fits'][kind]['theta']
                scores={k:math.fsum(theta[i] for i in range(12) if k>>i&1) for k in mass}
                shift=max(scores.values());logz=shift+math.log(math.fsum(v*math.exp(scores[k]-shift) for k,v in mass.items()))
                bits[kind]=-(math.log(r)+scores[mask]-logz)/math.log(2)
            rows.append({'doc':doc,'position':pos,'y':y,'bits':bits})
        phase({'stage':'score_doc_ready','doc':doc,'rows':len(ys)})
    totals={kind:math.fsum(row['bits'][kind] for row in rows) for kind in ('R','FIXED',*KINDS)}
    return {'events':len(rows),'rows':rows,'bits':totals,'bpc':{k:v/len(rows) for k,v in totals.items()}}
