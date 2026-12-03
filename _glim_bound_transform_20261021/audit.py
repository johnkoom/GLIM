"""Original dense priors and independent Unicode prefix-likelihood audit."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import time,json,math,gc,sys,hashlib
from pathlib import Path
START=time.perf_counter()
import numpy as np
from collections import Counter
from scipy.special import logsumexp
from pipeline import load,original
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'output'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def independent_catalogue(documents):
    evidence={}
    for doc in documents:
        import re
        values=re.findall('[가-힣]+',doc['text'])
        for i,y in enumerate(values):
            for x in values[max(0,i-16):i]:
                lower=max(1,len(x)-3,len(y)-3);upper=min(32,len(x),len(y))
                for j in range(lower,upper+1):
                    if x[:j]!=y[:j]:continue
                    a=x[j:];b=y[j:]
                    if a==b:continue
                    row=evidence.setdefault((a,b),[set(),set(),0]);row[0].add(x[:j]);row[1].add(doc['pageid']);row[2]+=1
    rows=[(key,v) for key,v in evidence.items() if len(v[0])>=3 and len(v[1])>=2]
    # Production ordering is lexicographic native code, not Unicode order.
    return rows

def main():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    assert all(sha(HERE/n)==h for n,h in c['sources'].items()) and all(sha(Path(n))==h for n,h in c['inputs'].items())
    assert json.loads((OUT/'WATCH.json').read_text(encoding='utf-8'))['status']=='COMPLETE'
    documents=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()];byid={d['pageid']:d for d in documents}
    book=json.loads(Path(c['codec']).read_text(encoding='utf-8'));codes=book['native58'];inverse={v:chr(0xac00+i) for i,v in enumerate(codes)}
    encode=lambda s:tuple(codes[ord(ch)-0xac00] for ch in s)
    decode=lambda values:''.join(inverse[v] for v in values)
    def verify_catalogue(ds,actual):
        rows=independent_catalogue(ds)
        rows.sort(key=lambda p:(-len(p[1][0]),-len(p[1][1]),-p[1][2],(encode(p[0][0]),encode(p[0][1]))))
        expected={};counts={}
        for (a,b),v in rows:
            if len(expected)>=256:break
            if counts.get(a,0)>=8:continue
            counts[a]=counts.get(a,0)+1;expected[(encode(a),encode(b))]=(len(v[0]),len(v[1]),v[2])
        assert set(actual)==set(expected)
        for key,value in actual.items():assert (value['support'],value['documents'],value['observations'])==expected[key]
        return {'documents':len(ds),'selected_rules':len(expected)}
    old=original()
    sys.path.insert(0,str(ROOT/'_glim_sparse_belief_20261020'))
    import importlib.util
    spec=importlib.util.spec_from_file_location('independent_dense_filter',ROOT/'_glim_sparse_belief_20261020/check_v2.py')
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    anchor_checks=[];catalogue_checks=[]
    batches=[]
    for seed in c['seeds']:
        seen=[]
        for index,ids in enumerate(c['folds'][str(seed)]):
            folder=OUT/f'FOLD_{seed}_{index}';r=json.loads((folder/'RESULT.json').read_text(encoding='utf-8'));saved=load(folder/'PRIOR.pkl.gz')
            assert sha(folder/'PRIOR.pkl.gz')==r['prior_sha256'] and r['held_ids']==ids and not set(ids)&set(r['background_ids'])
            assert len(r['background_ids'])==96 and saved['stage']==96;seen+=ids
            catalogue_checks.append(verify_catalogue([byid[i] for i in r['background_ids']],load(folder/'CATALOGUE.pkl.gz')))
            expected_unigram=Counter(y for i in r['background_ids'] for y in [*map(ord,byid[i]['text']),0x110000])
            actual_unigram,total=saved['parent']['U'][()]
            assert dict(expected_unigram)==actual_unigram and sum(expected_unigram.values())==total
            batches.append((str(folder),folder/'PRIOR.pkl.gz',folder/'TRACES.pkl.gz'));del saved
        assert sorted(seen)==sorted(d['pageid'] for d in documents if d['partition']=='TRAIN') and len(seen)==len(set(seen))==128
    evaluation=load(OUT/'EVALUATION_TRACES.pkl.gz');batches.append(('FINAL',Path(c['final_prior']),OUT/'EVALUATION_TRACES.pkl.gz'))
    # Keep one prior batch live at a time; do not retain dense arrays across batches.
    for label,prior_path,trace_path in batches:
        saved=load(prior_path);trace=load(trace_path)
        raw=[(t['id'],[*map(ord,byid[t['id']]['text']),0x110000]) for t in trace];ns=old.namespace(book,'JAMO');codec=old.DirectCodec(book,'JAMO')
        prepared=old.records(raw,saved['parent'],saved['relations'],codec,ns);compiled=old.compile_set(prepared,'JAMO','SPARSE',book,old.FieldPlan(book))
        ps,bits,_=ref.dense_reference(compiled,np.asarray(saved['theta']),0);offset=0;maximum=0.;mh_max=0.
        marginal=old.records.__globals__['ParentMarginals'](saved['parent'],ns,codec)
        for t,(identity,values) in zip(trace,raw):
            assert t['id']==identity and len(t['p0'])==len(values)
            maximum=max(maximum,float(np.max(abs(np.asarray(ps[offset:offset+len(values)])-t['p0']))));offset+=len(values)
            state=(0x110001,0x110001,(),())
            for y,h in zip(values,t['h']):
                expected=marginal.evaluate(state,0xac00)[1];mh_max=max(mh_max,abs(expected-h));state=ns['advance'](state,y)
        assert maximum<=1e-12 and mh_max<=1e-12
        anchor_checks.append({'batch':label,'events':offset,'max_probability_error':maximum,'max_han_mass_error':mh_max})
        del prepared,compiled,ps,marginal,saved,trace;gc.collect()
    del batches;gc.collect()
    catalogue=load(OUT/'FINAL_CATALOGUE.pkl.gz');catalogue_checks.append(verify_catalogue([d for d in documents if d['partition']=='TRAIN'],catalogue))
    unicode_catalogue={(decode(a),decode(b)):r for (a,b),r in catalogue.items()}
    def proposals(bank,cache):
        context=bank[-1] if bank else '';copies=[];other=[]
        for age,source in enumerate(reversed(bank[-16:]),1):
            copies.append((source,source,'','',age,1,context))
            if cache:continue
            for a,b in unicode_catalogue:
                if a and not source.endswith(a):continue
                stem=source[:-len(a)] if a else source
                if not 1<=len(stem)<=32 or len(stem+b)>64:continue
                other.append((stem+b,stem,a,b,age,unicode_catalogue[a,b]['support'],context))
        other.sort(key=lambda p:(-math.log(p[5])+math.log1p(p[4]),p[4],(encode(p[2]),encode(p[3])),encode(p[0])))
        return copies+other[:16]
    def candidate_score(program,model,permutations):
        word,stem,a,b,age,support,context=program;theta=model['theta'];rules=model['rule_ids'];r=len(rules)
        score=math.log(support)-math.log1p(age)+theta[rules[encode(a),encode(b)]]-theta[r]*math.log1p(age)
        if model['kind']=='NO_BIT':return score
        target=b[0] if b else word[-1];slots=(stem[-1],context[-1] if context else None,context[-2] if len(context)>1 else None)
        def fields(ch):
            if ch is None:return (19,21,28)
            i=ord(ch)-0xac00;return (i//588,i//28%21,i%28)
        offset=r+1
        if model['kind'] in ('FREE','CACHE_FREE'):
            tf=fields(target)
            for slot in slots:
                sf=fields(slot)
                for f,n in enumerate((19,21,28)):
                    for g,m in enumerate((19,21,28)):score+=theta[offset+sf[f]*(m+1)+tf[g]];offset+=(n+1)*(m+1)
        else:
            def feature(ch):
                if ch is None:return 0
                if model['kind']=='NATIVE':return codes[ord(ch)-0xac00]
                return sum(permutations[f][i]<<shift for f,(i,shift) in enumerate(zip(fields(ch),(37,23,0))))
            for k,slot in enumerate(slots):
                source=feature(slot);target_code=feature(target);difference=source^target_code
                score+=sum(theta[offset+863*k+bit] for bit in range(58) if difference&(1<<bit))
                for tb in range(23):
                    if not source&(1<<tb):continue
                    score+=sum(theta[offset+863*k+58+21*tb+cb] for cb in range(21) if target_code&(1<<(37+cb)))
                    score+=sum(theta[offset+863*k+58+483+14*tb+vb] for vb in range(14) if target_code&(1<<(23+vb)))
                if slot is None:score+=theta[offset+2589+2*k]
                if target is None:score+=theta[offset+2590+2*k]
        return float(score)
    expected={};all_checks=[];summaries={};bits_by_name={}
    for name in c['names']:
        if name=='FROZEN':model=None
        else:
            folder=OUT/name;fit=json.loads((folder/'FIT.json').read_text(encoding='utf-8'));assert fit['model_sha256']==sha(folder/'MODEL.pkl.gz')
            model=load(folder/'MODEL.pkl.gz');assert abs(model['lambda']-(0. if model['null'] else float(1/(1+math.exp(-model['theta'][-1])))))<=1e-15
        permutations=[]
        if model:
            rng=np.random.default_rng(model['seed'])
            for (shift,width),ix in zip(((37,21),(23,14),(0,23)),([i*588 for i in range(19)],[i*28 for i in range(21)],range(28))):permutations.append(rng.permutation([(codes[i]>>shift)&((1<<width)-1) for i in ix]).tolist())
        ps=[];docbits=[]
        for t in evaluation:
            text=byid[t['id']]['text'];values=list(text)+['<EOS>'];assert len(values)==len(t['p0']);position=0;bank=[];local=[]
            while position<len(values):
                programs=proposals(bank,model['kind']=='CACHE_FREE') if model and not model['null'] else []
                end=position
                while end<len(values) and len(values[end])==1 and '가'<=values[end]<='힣':end+=1
                target=''.join(values[position:end]);assert end<len(values)
                if programs:
                    scores=np.asarray([candidate_score(p,model,permutations) for p in programs]);logweights=scores-logsumexp(scores);lam=model['lambda'];logbase=0.;lastmix=0.
                    for j in range(position,end+1):
                        logbase+=math.log(t['p0'][j]);prefix=''.join(values[position:j+1]) if j<end else target
                        selected=[i for i,p in enumerate(programs) if p[0].startswith(prefix)] if j<end else [i for i,p in enumerate(programs) if p[0]==target]
                        lc=float(logsumexp(logweights[selected])) if selected else -np.inf
                        if j==end:lc+=math.log(t['p0'][j])-math.log1p(-t['h'][j])
                        current=float(np.logaddexp(math.log1p(-lam)+logbase,math.log(lam)+lc));local.append(math.exp(current-lastmix));lastmix=current
                else:local.extend(map(float,t['p0'][position:end+1]))
                if target:bank.append(target);bank=bank[-16:]
                position=end+1
            ps.extend(local);docbits.append(math.fsum(-math.log2(p) for p in local))
        expected[name]=ps;bits_by_name[name]=np.asarray(docbits)
    for name,kind in c['evaluation_order']:
        label=f'EVAL_{name}_{kind}';folder=OUT/label;r=json.loads((folder/'RESULT.json').read_text(encoding='utf-8'));actual=load(folder/'PROBABILITIES.pkl.gz')
        assert len(actual)==len(expected[name])==106147
        error=max(abs(a-b) for a,b in zip(actual,expected[name]));assert error<=1e-12
        assert len(r['documents'])==88
        for row,t,bits in zip(r['documents'],evaluation,bits_by_name[name]):assert row['id']==t['id'] and row['events']==len(t['values']) and abs(row['bits']-bits)<1e-8
        w=json.loads((OUT/(label+'.watch.json')).read_text(encoding='utf-8'))
        summaries[label]={'bpc':r['bpc'],'adapter_wall_seconds':r['work_finished_perf_counter']-w['started_perf_counter'],'cpu':r['cpu_self_seconds'],'noncopy_only_hit_segments':sum(d.get('noncopy_only_hit_segments',0) for d in r['diagnostics'])}
        all_checks.append({'case':label,'probability_comparisons':len(actual),'max_error':error})
    events=np.asarray([len(t['values']) for t in evaluation]);rng=np.random.default_rng(2026102101);draws=rng.integers(0,88,size=(1000,88));comparisons={};passes=[]
    controls=[n for n in c['names'] if not n.startswith('NATIVE_')]
    for seed in c['seeds']:
        name=f'NATIVE_{seed}';rows={}
        for control in controls:
            delta=bits_by_name[control]-bits_by_name[name];sample=delta[draws].sum(axis=1)/events[draws].sum(axis=1)
            rows[control]={'gain_bpc':float(delta.sum()/events.sum()),'ci95':np.quantile(sample,[.025,.975]).tolist()}
        passed=all(r['gain_bpc']>=c['quality_gain_bpc'] and r['ci95'][0]>0 for r in rows.values());passes.append(passed);comparisons[name]={'passed':bool(passed),'against':rows}
    verdict='DEVELOPMENT_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if all(passes) else 'NO_GAIN_IN_REGISTERED_VARIABLE_TRANSFORM_SCOPE'
    result={'verdict':verdict,'summaries':summaries,'comparisons':comparisons,'anchor_checks':anchor_checks,'catalogue_checks':catalogue_checks,'probability_checks':all_checks,'evaluation_documents':88,'evaluation_events':106147,'prior_exposed':True,'breakthrough':False,'persistent_goal_must_remain_active':True,'cpu_self_seconds':time.process_time(),'audit_wall_seconds':time.perf_counter()-START}
    with (OUT/'AUDIT_RESULT.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    lines=['# 원문 결속·문맥 변환 개발 결과','',verdict,'','| 방식 / 입력 | BPC | 추가 실행 초 | 변환만의 적중 구간 |','|---|---:|---:|---:|']
    for name,r in summaries.items():lines.append(f'| {name} | {r["bpc"]:.9f} | {r["adapter_wall_seconds"]:.3f} | {r["noncopy_only_hit_segments"]} |')
    lines+=['','추가 실행은 공통 동결배경 trace 준비 비용을 제외한다. 전체 비용에는 공통 준비와 배경학습8회·호출학습10회·저장/입력변환/감사를 포함한다. 속도 우위 주장이 아니다.','변환 적중은 후보 포함/정답 일치 진단이며 독립 새X 일반화나 의미 관계 성공이 아니다.','노출88문서106147사건의 개발 결과다. 양성도 미노출 확인·재현 전 획기적 성과가 아니다.','사후 루미·레드팀 검토 대기.','','| 단계 | 상태 |','|---|---|','| ① | 기존 완료 |','| ② | 구현2/2·효과0/2 |','| ③ | 대기 |','| ④ | 대기 |','| ⑤ | 대기 |','| ⑥ | 대기 |','전체달성률 산정불가. 상시GOAL active.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(json.dumps({'verdict':verdict,'comparisons':comparisons}))
if __name__=='__main__':main()
