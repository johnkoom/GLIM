import core as k
import numpy as np,math
k.verify();books=k.codebooks()
sources=('가','나','가가','나가');contexts=('라','러','라라','러라');rows=[];labels=[];docs=[];hidden=[]
for doc in range(8):
    for b in sources:
        for a in contexts:
            label=1+int((b[0]=='나') != (a[0]=='러'))
            for rep in range(20):
                rows.append(dict(w='아' if label==1 else '자',d=32,doc=doc,sources=[b,a]));labels.append(label);docs.append(doc);hidden.append(b=='나' and a=='러')
hidden=np.array(hidden);labels=np.array(labels);docs=np.array(docs)
parent=k.read(k.B85/'MODEL.json');active,_,codes=k.input_state(parent,rows,books);assert active.all()
pri=np.tile([.1,.45,.45],(len(rows),1));ca=dict(cat=labels,lp0=np.full(len(rows),-np.inf),lb=np.zeros(len(rows)))
train=~hidden;xc={f:codes[f][train] for f in k.FAMILIES};fold=docs[train]%2
model=k.fit_routes(pri[train],k.old.subset(ca,train),xc,fold,'SMOKE')
descriptor=model['models']['TRUE_PAIR']['descriptor'];assert descriptor and len(descriptor)==2
scores={}
hc={f:codes[f][hidden] for f in k.FAMILIES}
for arm,m in model['models'].items():
    ids,_=k.route(hc,m['family'],m['descriptor']);scores[arm]=float(-k.basis.logs(m['theta'],ids,pri[hidden],k.old.subset(ca,hidden)).sum()/math.log(2))
for arm in ('CONST','TRUE_SOURCE','TRUE_CONTEXT','ADDITIVE_SAME_PAIR'):assert scores['TRUE_PAIR']<scores[arm]
# Gradient checks on FULL and additive subspace at fixed nonzero parameters.
checks=[]
ids,_=k.route(xc,'TRUE',descriptor);cc=k.old.subset(ca,train);p=pri[train]
for kind in ('FULL','MASS','ADDITIVE'):
    size=4 if kind=='MASS' else (3 if kind=='ADDITIVE' else 4)*2;x=np.linspace(-.2,.2,size);fun=k.centerfun(ids,p,cc,4,kind);_,g=fun(x)
    for j in range(size):
        hi=x.copy();lo=x.copy();hi[j]+=1e-5;lo[j]-=1e-5;fd=(fun(hi)[0]-fun(lo)[0])/2e-5
        err=abs(fd-g[j]);assert err<1e-5;checks.append(float(err))
# Exact native descriptor reads vs encoder on all legal syllables.
read_checks=0
for d in descriptor:
    for i in range(11172):
        assert int((books['TRUE'][i]>>np.uint64(d[2]))&np.uint64(1)) == ((int(k.old.enc.encode_syllable(chr(0xac00+i)),2)>>d[2])&1)
        read_checks+=1
k.write('SMOKE.json',dict(status='PASS',roles_learned_from_FIT_predicates=True,not_new_XOR_principle=True,
    hidden_input_cell_rows=int(hidden.sum()),learned_TRUE_pair_descriptor=descriptor,hidden_loss_bits=scores,
    FULL_MASS_ADDITIVE_gradient_max_error=max(checks),native_legal_syllable_descriptor_checks=read_checks,
    not_natural_or_GLim_ownership=True))
print('SMOKE PASS',descriptor,{x:round(scores[x]-scores['TRUE_PAIR'],4) for x in ('CONST','TRUE_SOURCE','TRUE_CONTEXT','ADDITIVE_SAME_PAIR')})
