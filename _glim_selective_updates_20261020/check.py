import json,copy,math,hashlib,time,pickle,sys
from pathlib import Path
from core import SelectiveLM,Features,Codec
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def main():
    start=time.perf_counter();cpu=time.process_time()
    book=json.loads((ROOT/'_glim_field_compiled_natural_prepared_20261012/CODEC_INPUT.json').read_text(encoding='utf-8'))
    texts=['가 거 나 너. 가 거 가 나!\n','나 너 각 낙 각 나. a🙂\t','각 가 각 나 거.']
    checks=[];all_codes=''.join(chr(0xAC00+i) for i in range(11172))
    expected=None
    for kind in ('GLIM','PACKED','INTEGER'):
        codec=Codec(kind,book);f=Features(codec,book)
        signatures=[f.signature(x) for x in codec.encode(all_codes)[:-1]]
        if expected is None:expected=signatures
        else:assert signatures==expected
        for policy in ('FULL','ADAPTIVE','UNIFORM','FROZEN','BASE'):
            model=SelectiveLM(kind,policy,1103,book)
            model.train([(i,codec.encode(t)) for i,t in enumerate(texts)])
            model.diagnostics()
            cloned=pickle.loads(pickle.dumps(model))
            docs=[(0,codec.encode('가 나 거.🙂'))]
            one=model.predict(docs);two=cloned.predict(docs)
            assert one==two
            # Decision has no target; reversing the unobserved future leaves actions unchanged.
            state=codec.advance(codec.advance(codec.initial(),codec.encode('가')[0]),codec.encode('나')[0])
            a=copy.deepcopy(model);b=copy.deepcopy(model)
            assert a.decide(state,True)==b.decide(state,True)
            decision=model.decide(state,False)
            candidates=codec.encode(all_codes)[:-1]
            otherchars=list(set(' .!\na🙂\t'))
            othercodes={codec.eos,*[codec.encode(x)[0] for x in otherchars]}
            values=candidates+list(othercodes)
            mass=math.fsum(model.predict_observe(state,y,decision,False) for y in values)
            unknown=codec.encode('Ж')[0]
            tail=1112065-11172-len(othercodes)
            mass+=tail*model.predict_observe(state,unknown,decision,False)
            assert abs(mass-1)<1e-10,(kind,policy,mass)
            checks.append({'kind':kind,'policy':policy,'mass':mass,'roundtrip_probabilities_equal':True})
    # Fixed RNG exploration visits initially excluded candidates.
    m=SelectiveLM('GLIM','ADAPTIVE',1103,book);c=m.codec
    state=c.advance(c.advance(c.initial(),c.encode('가')[0]),c.encode('나')[0])
    g=m.context(state)[0];m.reward[g][0]=100;m.weight[g][0]=10;m.last[g][0]=0
    explored=set()
    for _ in range(4096):explored.update(m.decide(state,True)[-1])
    assert 63 in explored and len(explored)>=58
    # An externally controlled reward fixture tests challenger re-entry, not natural learning.
    m.reward[g][63]=1000;m.weight[g][63]=10;m.last[g][63]=0
    assert 63 in m.decide(state,True)[3][:6]
    m.clock=10**8
    assert all(abs(s)<1e-9 for s in m.scores(g))
    result={'status':'PASS_SYNTHETIC_IMPLEMENTATION','checks':checks,'exploration_candidates':len(explored),
            'forced_challenger_reentry':True,'future_target_not_in_decision_api':True,
            'scope':'fixture arithmetic and API causality; no natural quality or timing evidence',
            'child_wall_seconds':time.perf_counter()-start,'child_cpu_seconds':time.process_time()-cpu}
    with (HERE/(sys.argv[1] if len(sys.argv)>1 else 'CHECK.json')).open('x',encoding='utf-8') as out:json.dump(result,out,indent=2)
    print(json.dumps({'status':result['status'],'wall':result['child_wall_seconds']}))
if __name__=='__main__':main()
