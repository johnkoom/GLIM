"""Learn common character parent from prior FIT, then generate new synthetic documents."""
import core as c
from collections import Counter
import random,time
tick=time.perf_counter();OLD=c.ROOT/'_glim_relative_role_b139_20261008'
book=c.load(OLD/'ADDRESS_BOOK.json');rows=c.load(OLD/'TRAIN.json');learned=c.load(OLD/'MODEL.json')['models']['RELATIVE_ROLE_JOINT']
inverse={x['key']:x['word'] for k in ('sources','contexts','outputs') for x in book[k]}
counts=Counter();chunks=0
for row in rows:
    for w,n in [(inverse[row['source']],row['n']),(inverse[row['context']],row['n']),
                (book['outputs'][0]['word'],row['output0']),(book['outputs'][1]['word'],row['n']-row['output0'])]:
        for ch in w:counts[ch]+=n
        chunks+=n
white=[z for z in range(c.EOS) if not 0xd800<=z<=0xdfff and chr(z).isspace()]
m={'chars':{c.key(ch):n for ch,n in counts.items()},'char_total':sum(counts.values()),'chunks':chunks,
   'stop':chunks/(chunks+sum(counts.values())),'boundary_counts':{'32':2400,str(c.EOS):1200},'boundary_size':len(white)+1,
   'U':c.EOS-2048-len(white),'literal_words':[d['word'] for d in book['outputs']],
   'grid':[i/20 for i in range(1,20)],'theta':learned['theta'],
   'contexts':[{'word':d['word'],'key':c.key(d['word']),'class':learned['u'][i]} for i,d in enumerate(book['contexts'])],
   'true_source_parents_provided':False,'source_roles_provided':False,'new_word_role_global_fit':False,
   'old_train_sha256':c.sha(OLD/'TRAIN.json'),'old_model_sha256':c.sha(OLD/'MODEL.json')}
c.save('MODEL.json',m);c.save('PARENT_OBSERVATIONS.json',{'raw_chars':dict(counts),'weighted_chunks':chunks,'whitespace_scalars':white})
P=c.Predictor(m);rng=random.Random(2026100801);chars=list(counts);weights=[counts[x] for x in chars]
def char():
    if rng.random()<m['char_total']/(m['char_total']+1):return rng.choices(chars,weights=weights)[0]
    while True:
        z=rng.randrange(c.EOS)
        if not 0xd800<=z<=0xdfff and not chr(z).isspace():return chr(z)
def Gword():
    out=[]
    while rng.random()>m['stop']:out.append(char())
    return ''.join(out)
sources=['거','너','더','러','머','버','서','어','저','새가','새나','가A']
worlds=[(b,r) for b in (.2,.5,.8) for r in range(3)]+[(.37,0),(.63,0),(.5,3)]
docs=[];oracle=[]
for sid,(source,(b,r)) in enumerate(zip(sources,worlds)):
    oracle.append({'source':source,'key':c.key(source),'b':b,'role':r,'matched_family':sid<9})
    for step in range(192):
        ctx=0 if step<64 else 1 if step<128 else step%2
        cw=m['contexts'][ctx+2*(step%2)]['word']
        if step in (63,127,191):cw='처음';ctx=2
        role=(1+(step//16)%2) if r==3 else r
        p=(.75*b+.25*P.GS[0])/P.K
        delta=0 if role==0 or ctx==2 else m['theta'][2*(role-1)+ctx]
        p=1/(1+c.math.exp(-c.math.log(p/(1-p))-delta))
        if rng.random()<P.K:w=P.S[0] if rng.random()<p else P.S[1]
        else:
            w=Gword()
            while w in P.S:w=Gword()
        docs.append({'source_id':sid,'step':step,'text':cw+' '+source+' '+w})
c.save('DOCS.json',docs);c.save('ORACLE.json',oracle)
c.save('PREP_COST.json',{'seconds':time.perf_counter()-tick,'common_parent_fits':1,'new_natural_reads':0,'new_source_global_fits':0})
print(c.json.dumps({'docs':len(docs),'sources':len(sources),'prepare_seconds':time.perf_counter()-tick}))
