"""Independent raw-Unicode counts, routes and likelihood; no fit restart."""
import copy,math,json
from collections import Counter,defaultdict
from fractions import Fraction
import numpy as np
import core as c

c.verify();frozen=c.load(c.H/'MODEL_FREEZE.json')
assert c.sha(c.H/'MODEL.json')==frozen['MODEL'] and c.sha(c.H/'PARENT.json')==frozen['PARENT']
model=c.load(c.H/'MODEL.json');parent=c.load(c.H/'PARENT.json');result=c.load(c.H/'RESULT.json')
inner=c.load(c.H/'INNER_FIT_STATE.json')
assert c.sha(c.H/'INNER_FIT_STATE.json')==c.load(c.H/'INNER_FREEZE.json')['sha256']
assert set(parent['training_docs'])==c.A and set(inner['training_docs'])==c.INNER_FIT
with np.load(c.B71/'TRAIN_ROWS.npz') as z:
    D,Y=z['doc'],z['y'];docs={int(d):list(map(int,Y[D==d])) for d in set(D)}
assert set(docs)==c.A|c.B
assert all(0<=v<=c.EOS and not 0xd800<=v<=0xdfff for ys in docs.values() for v in ys)

def rawrows(ids):
    out=[]
    for doc in sorted(ids):
        text=docs[doc];assert text[-1]==c.EOS
        start=0;history=[];prev2=prev=c.START;prefix=''
        state=(prev2,prev,prefix,())
        for pos,y in enumerate(text):
            if y==c.EOS or chr(y).isspace():
                w=''.join(chr(v) for v in text[start:pos]);assert not any(ch.isspace() for ch in w)
                out.append({'doc':doc,'pos':start,'w':w,'d':y,
                            'h':(history[-2] if len(history)>=2 else None,history[-1] if history else None),
                            'state':state})
                if y!=c.EOS:history=history[-1:]+[w]
                prev2,prev=prev,y;start=pos+1;prefix='';state=(prev2,prev,prefix,tuple(history))
            else:prev2,prev=prev,y;prefix+=chr(y)
        assert start==len(text)
    return out

def reference_tables(ids):
    t={n:defaultdict(Counter) for n,a in c.LAYERS}
    for doc in sorted(ids):
        p2=p=c.START;prefix='';history=()
        for y in docs[doc]:
            keys={'U':(),'c1':(p,),'c2':(p2,p)}
            if len(history)>=2 and len(prefix)<=4 and all('가'<=ch<='힣' for ch in prefix):
                keys.update(u=prefix,RECENT=(history[-1],prefix))
            for n,k in keys.items():t[n][k][y]+=1
            p2,p=p,y
            if y==c.EOS:prefix=''
            elif chr(y).isspace():history=history[-1:]+(prefix,);prefix=''
            else:prefix+=chr(y)
    return {n:dict(v) for n,v in t.items()}

def convert_tables(saved):
    result={}
    for n,values in saved.items():
        result[n]={}
        for key,counts,N in values:
            if n=='u':k=c.literal(c.immutable(key))
            elif n=='RECENT':k=tuple(c.literal(c.immutable(v)) for v in key)
            else:k=tuple(key)
            assert len({y for y,n in counts})==len(counts) and all(n>0 for y,n in counts)
            count=Counter(dict(counts));assert sum(count.values())==N
            result[n][k]=count
    return result

rawparent=reference_tables(c.A);rawinner=reference_tables(c.INNER_FIT)
assert rawparent==convert_tables(parent['tables'])
assert rawinner==convert_tables(inner['parent'])
def refscalar(t,s,y):
    p2,p,prefix,h=s;q=Fraction(1,c.EOS-2048+1)
    keys={'U':(),'c1':(p,),'c2':(p2,p)}
    if len(h)>=2 and len(prefix)<=4 and all('가'<=ch<='힣' for ch in prefix):keys.update(u=prefix,RECENT=(h[-1],prefix))
    for n,a in c.LAYERS:
        if n not in keys:continue
        cs=t[n].get(keys[n],Counter());q=(cs.get(y,0)+a*q)/(sum(cs.values())+a)
    return float(q)

def refword(t,r):
    p2,p,prefix,h=r['state'];lp=0.
    for y in [*(ord(ch) for ch in r['w']),r['d']]:
        lp+=math.log(refscalar(t,(p2,p,prefix,h),y));p2,p=p,y
        if y==c.EOS:prefix=''
        elif chr(y).isspace():h=h[-1:]+(prefix,);prefix=''
        else:prefix+=chr(y)
    return lp

fragments={}
for name,(shift,width) in c.FIELDS.items():
    limits={'CHO':19,'JUNG':21,'JONG':28};scale={'CHO':588,'JUNG':28,'JONG':1}
    fragments[name]={int(c.enc.encode_syllable(chr(0xac00+scale[name]*v)),2)&(((1<<width)-1)<<shift):v for v in range(limits[name])}
for cp in range(0xac00,0xd7a4):
    a=c.word(chr(cp));assert c.literal(a)==chr(cp)
    n=cp-0xac00
    for j,name in enumerate(c.FIELDS):assert fragments[name][c.field(a,'FIRST',name)]==(n//588,n//28%21,n%28)[j]
for w in ['','한글3','한글.','x한🙂','\t한','ABC','한\u0301']:
    assert c.literal(c.word(w))==w
    assert all((t=='G')==('가'<=ch<='힣') for ch,(t,v) in zip(w,c.word(w)))

def rawfield(w,edge,name):
    if not w:return None
    ch=w[0 if edge=='FIRST' else -1]
    if not '가'<=ch<='힣':return None
    n=ord(ch)-0xac00;return (n//588,n//28%21,n%28)[('CHO','JUNG','JONG').index(name)]
def rawpred(p,h):
    if p[0]=='PRESENT':return h[p[1]] is not None
    if p[0]=='HAN':return bool(h[p[1]]) and all('가'<=ch<='힣' for ch in h[p[1]])
    if p[0]=='LENGTH':return h[p[1]] is not None and len(h[p[1]])<=p[2]
    if p[0]=='EXACT':return h[p[1]] is not None and h[p[1]]==c.literal(c.immutable(p[2]))
    if p[0]=='VALUE':
        v=rawfield(h[p[1]],p[2],p[3]);return v is not None and v==fragments[p[3]][p[4]]
    assert p[0]=='RELATION'
    a,b=rawfield(h[0],p[1],p[3]),rawfield(h[1],p[2],p[3])
    return a is not None and b is not None and a==b
def rawroute(m,h,n=None):
    n=m['tree'] if n is None else n;path=[]
    while 'condition' in n:
        b=int(rawpred(m['conditions'][n['condition']],h));path.append(b);n=n['children'][b]
    return n,path
def decode_atom(a):return (c.literal(c.immutable(a[0])),a[1])
def logadd(a,b):
    if a==-math.inf:return b
    if b==-math.inf:return a
    top=max(a,b);return top+math.log1p(math.exp(min(a,b)-top))

fit=rawrows(c.A);dev=rawrows(c.B);ifit=rawrows(c.INNER_FIT);ivalid=rawrows(c.INNER_VALID)
source_rows=c.load(c.B77/'TRAIN_RECORDS.json');original={(r['doc'],r['pos']):(r['w'],r['d']) for r in source_rows}
assert len(original)==len(fit)+len(dev)==10382
for rows in [fit,dev]:
    assert all(original[(r['doc'],r['pos'])]==(r['w'],r['d']) for r in rows)
    assert sum(len(r['w'])+1 for r in rows)==sum(len(docs[d]) for d in {r['doc'] for r in rows})
    native=c.parse_docs(docs,{r['doc'] for r in rows})
    assert all((r['doc'],r['pos'],r['w'],r['d'],r['h'])==(n['doc'],n['pos'],n['w'],n['d'],n['h']) for r,n in zip(rows,native))

def check_counts(base,m,rows):
    counts=Counter((r['w'],r['d']) for r in rows);atoms=[decode_atom(a) for a in base['atoms']]
    assert base['root_n']==len(rows) and base['tau']==64 and base['alpha']==.5
    assert len(set(atoms))==len(atoms) and set(atoms)==set(counts)
    assert len({k for k,n in base['root_counts']})==len(base['root_counts'])
    assert sum(n for k,n in base['root_counts'])==base['root_n']
    assert all(0<=k<len(atoms) and n>0 for k,n in base['root_counts'])
    assert all(not any(ch.isspace() for ch in w) and (d==c.EOS or chr(d).isspace()) for w,d in atoms)
    assert Counter({atoms[k]:n for k,n in base['root_counts']})==counts
    if 'tree' not in m:return
    observed=defaultdict(Counter);sizenodes={}
    for r in rows:
        n=m['tree'];path=()
        while True:
            observed[path][(r['w'],r['d'])]+=1;sizenodes[path]=n
            if 'condition' not in n:break
            b=int(rawpred(m['conditions'][n['condition']],r['h']));path=path+(b,);n=n['children'][b]
    def inspect(n,path):
        assert n['n']==sum(v for k,v in n['counts'])
        assert len({k for k,v in n['counts']})==len(n['counts'])
        assert all(0<=k<len(atoms) and v>0 for k,v in n['counts'])
        assert n['n']==sum(observed[path].values())
        mass=(Fraction(sum(v for k,v in n['counts']))+base['tau']*Fraction(sum(v for k,v in base['root_counts']),base['root_n']))/(n['n']+base['tau'])
        assert mass==1
        assert Counter({atoms[k]:v for k,v in n['counts']})==observed[path]
        assert len(path)<=5
        if 'condition' not in n:return 1
        return inspect(n['children'][0],path+(0,))+inspect(n['children'][1],path+(1,))
    assert inspect(m['tree'],())<=32

for m in inner['models'].values():check_counts(inner['base'],m,ifit)
for m in model['models'].values():check_counts(model['base'],m,fit)
absolute=[p for p in inner['models']['RELATIVE']['conditions'] if p[0]!='RELATION']
assert absolute==inner['models']['ABSOLUTE']['conditions']
for name,m in inner['models'].items():
    assert len(m['conditions'])<=256 and m['split_evaluations']<=500000
    for p in m['conditions']:
        if p[0]=='EXACT':assert c.literal(c.immutable(p[2])) in {r['h'][p[1]] for r in ifit}
        if p[0]=='VALUE':assert any(rawpred(p,r['h']) for r in ifit)

def scorer(base):
    atoms=[decode_atom(a) for a in base['atoms']];indices={a:k for k,a in enumerate(atoms)}
    root=dict(base['root_counts']);cache={}
    def point(n,r,lpr):
        k=indices.get((r['w'],r['d']))
        if k is None:return lpr+math.log(1-base['alpha'])
        if id(n) not in cache:cache[id(n)]=dict(n['counts'])
        cs=cache[id(n)];mass=(cs.get(k,0)+base['tau']*root[k]/base['root_n'])/(n['n']+base['tau'])
        return logadd(lpr+math.log(1-base['alpha']),math.log(base['alpha'])+math.log(mass))
    return point

# Replay documented bottom-up validation pruning with independently computed
# Unicode routes/parent probabilities; no training or new structure search.
ivalid_lp=[refword(rawinner,r) for r in ivalid]
pruning_checks=0
for name,initial in inner['models'].items():
    current=copy.deepcopy(initial);point=scorer(inner['base'])
    for event in model['models'][name]['validation_pruning']:
        node=current['tree']
        for b in event['path']:node=node['children'][b]
        ii=[]
        for i,r in enumerate(ivalid):
            n=current['tree'];path=[]
            while 'condition' in n and len(path)<len(event['path']):
                b=int(rawpred(current['conditions'][n['condition']],r['h']));path.append(b);n=n['children'][b]
            if path==event['path']:ii.append(i)
        leaf=-math.fsum(point(node,ivalid[i],ivalid_lp[i]) for i in ii)/c.LN2
        child=-math.fsum(point(rawroute(current,ivalid[i]['h'],node)[0],ivalid[i],ivalid_lp[i]) for i in ii)/c.LN2
        assert len(ii)==event['valid_rows'] and abs(leaf-event['leaf_loss'])<1e-8 and abs(child-event['subtree_loss'])<1e-8
        assert event['pruned']==(leaf<=child+1e-10)
        if event['pruned']:node.pop('condition');node.pop('children')
        pruning_checks+=1
    def topology(n):return ('L',) if 'condition' not in n else (n['condition'],topology(n['children'][0]),topology(n['children'][1]))
    assert topology(current['tree'])==topology(model['models'][name]['tree'])

base=model['base'];point=scorer(base);rootleaf={'counts':base['root_counts'],'n':base['root_n']}
exact={}
for name,m in model['models'].items():
    if 'cells' not in m:continue
    lookup={}
    for key,counts,n in m['cells']:
        rawkey=tuple(c.literal(c.immutable(x)) for x in key) if name=='PAIR' else c.literal(c.immutable(key))
        lookup[rawkey]={'counts':counts,'n':n}
    expected=defaultdict(Counter)
    for r in fit:
        key=r['h'][1] if name=='SOURCE' else r['h'][0] if name=='CONTEXT' else r['h']
        if key is None or (name=='PAIR' and any(x is None for x in key)):continue
        expected[key][(r['w'],r['d'])]+=1
    assert set(expected)==set(lookup)
    for k,node in lookup.items():
        assert expected[k]==Counter({decode_atom(base['atoms'][i]):n for i,n in node['counts']})
        assert node['n']==sum(expected[k].values())==sum(n for i,n in node['counts'])
        assert len({i for i,n in node['counts']})==len(node['counts'])
        assert (Fraction(node['n'])+base['tau']*Fraction(sum(n for i,n in base['root_counts']),base['root_n']))/(node['n']+base['tau'])==1
    exact[name]=lookup

maximum=0.;independent={};names=['R','ROOT',*model['models'],'ADDITIVE']
knownatoms={(r['w'],r['d']) for r in fit}
knownsource={r['h'][1] for r in fit};knownpair={r['h'] for r in fit}
with np.load(c.H/'PREDICTIONS.npz') as saved:
    for split,rows in [('FIT',fit),('DEV',dev)]:
        values={n:[] for n in names};lps=[refword(rawparent,r) for r in rows]
        for r,lpr in zip(rows,lps):
            values['R'].append(lpr);values['ROOT'].append(point(rootleaf,r,lpr))
            for name,m in model['models'].items():
                if 'tree' in m:
                    node,path=rawroute(m,r['h']);native,cp=c.route(m,(c.word(r['h'][0]),c.word(r['h'][1])))
                    assert path==cp and native['counts']==node['counts']
                else:
                    key=r['h'][1] if name=='SOURCE' else r['h'][0] if name=='CONTEXT' else r['h']
                    node=exact[name].get(key,rootleaf)
                values[name].append(point(node,r,lpr))
            values['ADDITIVE'].append(logadd(values['SOURCE'][-1],values['CONTEXT'][-1])-math.log(2))
        independent[split]={}
        for n,v in values.items():
            error=float(np.max(np.abs(np.array(v)-saved[split+'_'+n])));maximum=max(maximum,error);assert error<1e-10
            loss=-math.fsum(v)/c.LN2;assert abs(loss-result['scores'][split][n]['loss_bits'])<1e-7
            independent[split][n]=np.array(v)

        symbols=sum(len(r['w'])+1 for r in rows)
        doc=np.array([r['doc'] for r in rows]);ds=sorted(set(map(int,doc)))
        groups={'new_joint_atom':np.array([(r['w'],r['d']) not in knownatoms for r in rows]),
                'new_source':np.array([r['h'][1] not in knownsource for r in rows]),
                'new_pair':np.array([r['h'] not in knownpair for r in rows]),
                'mixed_or_nonHan_history':np.array([any(w is not None and not (bool(w) and all('가'<=ch<='힣' for ch in w)) for w in r['h']) for r in rows])}
        assert result['data'][split]=={'rows':len(rows),'symbols':symbols,'docs':ds,'groups':{k:int(m.sum()) for k,m in groups.items()}}
        for n,v in independent[split].items():
            entry=result['scores'][split][n];gain=(v-independent[split]['ROOT'])/c.LN2
            assert abs(entry['BPC']+math.fsum(v)/c.LN2/symbols)<1e-10
            assert abs(entry['gain_vs_ROOT_bits']-math.fsum(gain))<1e-7
            assert [d for d,g in entry['per_doc_gain_vs_ROOT_bits']]==ds
            assert all(abs(g-math.fsum(gain[doc==d]))<1e-7 for d,g in entry['per_doc_gain_vs_ROOT_bits'])
            assert set(entry['groups_vs_ROOT_bits'])==set(groups)
            assert all(abs(entry['groups_vs_ROOT_bits'][k]-math.fsum(gain[m]))<1e-7 for k,m in groups.items())

# A known finite hierarchy and uniform base normalize every scalar row.
# Its fixed positive lower bound gives almost-sure word and EOS termination.
lower=Fraction(1,c.EOS-2048+1)
for name,a in c.LAYERS:
    maximumN=max(sum(cs.values()) for cs in rawparent[name].values())
    lower*=Fraction(a,maximumN+a)
assert float(lower)>0 and abs(float(lower)-parent['minimum_scalar_lower_bound'])<1e-30
virtual={**dev[0],'w':'한A'*128,'d':c.EOS}
vlp=refword(rawparent,virtual);assert math.isfinite(vlp) and math.exp(vlp)==0
vp=point(rootleaf,virtual,vlp);assert math.isfinite(vp) and vp==vlp+math.log(.5)
for name,m in model['models'].items():
    if 'tree' in m:
        node=rawroute(m,virtual['h'])[0];assert point(node,virtual,vlp)==vp

controls=['R','ROOT','SOURCE','CONTEXT','ADDITIVE','PAIR','LEXICAL','ABSOLUTE']
devvals=independent['DEV'];doc=np.array([r['doc'] for r in dev]);ds=sorted(set(map(int,doc)))
dg=np.array([[float(((devvals[n]-devvals['ROOT'])/c.LN2)[doc==d].sum()) for d in ds] for n in ['RELATIVE',*controls]])
rng=np.random.default_rng(11003);draw=rng.integers(0,len(ds),(2000,len(ds)));boot=dg[:,draw].sum(axis=2)
ci=np.quantile(boot[0]-boot[1:].max(axis=0),[.025,.975]).tolist()
assert np.max(np.abs(np.array(ci)-result['DEV_strongest_control_document_CI_bits']))<1e-7
knownsource={r['h'][1] for r in fit};knownpair={r['h'] for r in fit}
pair=np.array([r['h'] not in knownpair for r in dev]);source=np.array([r['h'][1] not in knownsource for r in dev])
gates={'overall_best':all((devvals['RELATIVE'].sum()-devvals[n].sum())/c.LN2>1e-8 for n in controls),
       'new_pair_vs_absolute':float((devvals['RELATIVE']-devvals['ABSOLUTE'])[pair].sum())/c.LN2>1e-8,
       'new_source_vs_absolute':float((devvals['RELATIVE']-devvals['ABSOLUTE'])[source].sum())/c.LN2>1e-8,
       'best_control_doc_CI':ci[0]>0}
assert gates==result['gates']
assert result['status']==('LIMITED_DEVELOPMENT_SIGNAL' if all(gates.values()) else 'NO_GAIN_IN_NATURAL_PARTITION_SCOPE')
assert c.sha(c.H/'MODEL.json')==frozen['MODEL'] and c.sha(c.H/'PARENT.json')==frozen['PARENT']
c.save('AUDIT.json',{'status':'PASS_RAW_UNICODE_FIT_ONLY_PARENT_PARTITION_AND_JOINT_LIKELIHOOD_SCOPE',
                     'rows_checked':len(fit)+len(dev),'symbols_checked':sum(map(len,docs.values())),
                     'maximum_logprob_error':maximum,'mixed_codec_and_11172_syllables_checked':True,
                     'inner_pruning_decisions_checked':pruning_checks,'pruning_source_documents':sorted(c.INNER_VALID),
                     'full_A_recount_checked':True,'exact_word_controls_checked':True,
                     'actual_raw_two_chunks_checked':True,'all_boundary_and_EOS_checked':True,
                     'parent_scalar_lower_bound':float(lower),'word_and_document_termination_lower_bounds_positive':True,
                     'virtual_long_word_logprob':vlp,'underflow_log_mixture_checked':True,
                     'scientific_gates':gates,'model_frozen_unchanged':True,
                     'fresh_independent_documents_checked':False,'canonical_ownership_checked':False,
                     'learner_global_optimality_checked':False})
print(json.dumps({'audit':'PASS','gates':gates,'maximum_logprob_error':maximum,'pruning_decisions':pruning_checks}))
