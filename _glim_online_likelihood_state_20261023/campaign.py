"""Integrated likelihood-state campaign. CLI execution requires a sealed contract."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import sys,json,time,math,gzip,pickle,hashlib,gc
from pathlib import Path
from collections import Counter
import numpy as np
from runtime import Stream,MODES
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;OUT=HERE/'campaign_output'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    with Path(path).open('x',encoding='utf-8') as f:json.dump(value,f,indent=2,allow_nan=False)
def pack(path,value):
    with Path(path).open('xb') as raw:
        with gzip.GzipFile(fileobj=raw,mode='wb',mtime=0,compresslevel=3) as f:pickle.dump(value,f,protocol=5)
def unpack(path):
    with gzip.open(path,'rb') as f:return pickle.load(f)
def contract():
    c=json.loads((HERE/'CONTRACT.json').read_text(encoding='utf-8'))
    lock=json.loads((HERE/'LOCK.json').read_text(encoding='utf-8'))
    assert sha(HERE/'CONTRACT.json')==lock['contract_sha256']
    assert all(sha(p)==h for p,h in c['sources'].items())
    assert all(sha(p)==h for p,h in c['inputs'].items())
    return c
def book_for(c):return json.loads(Path(c['codec']).read_text(encoding='utf-8'))
def inventory(c):
    ds=[json.loads(s) for s in Path(c['documents']).read_text(encoding='utf-8').splitlines()]
    byid={d['pageid']:d for d in ds};assert len(byid)==len(ds)==216
    groups=c['folds'];train=[i for group in groups for i in group]
    assert len(train)==len(set(train))==128
    assert {d['pageid'] for d in ds if d['partition']=='TRAIN'}==set(train)
    return byid,train
def progress(stage,**kwargs):
    with (OUT/'PROGRESS.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'time':time.time(),'stage':stage,**kwargs})+'\n')


def prepare(c):
    byid,train=inventory(c);alltrain=set(train)
    for fold,held in enumerate(c['folds']):
        saved=unpack(c['meta_priors'][fold]);counts=Counter()
        for i in alltrain-set(held):counts.update([*map(ord,byid[i]['text']),0x110000])
        manifest=json.loads(Path(c['fold_manifests'][fold]).read_text(encoding='utf-8'))
        assert set(manifest['background_ids'])==alltrain-set(held)
        assert counts==saved['parent']['U'][()][0] and sum(counts.values())==saved['parent']['U'][()][1]
        del saved;gc.collect()
    saved=unpack(c['final_prior']);counts=Counter()
    for i in train:counts.update([*map(ord,byid[i]['text']),0x110000])
    assert counts==saved['parent']['U'][()][0]
    oldeval=unpack(c['old_eval']);assert len(oldeval)==88
    assert set(d['id'] for d in oldeval)==set(byid)-alltrain
    for d in oldeval:
        assert d['text']==byid[d['id']]['text'] and len(d['p0'])==len(d['text'])+1
    cached=unpack(c['old_cache_predictions']);nobit=unpack(c['old_nobit_predictions'])
    assert set(cached)==set(nobit)==set(d['id'] for d in oldeval)
    assert all(len(cached[d['id']])==len(nobit[d['id']])==len(d['p0']) for d in oldeval)
    n=sum(len(d['text'])+1 for d in byid.values() if d['pageid'] in alltrain)
    assert n==181760 and sum(len(d['p0']) for d in oldeval)==106147
    write(OUT/'PREPARE.json',{'train_documents':128,'train_events':n,'evaluation_documents':88,'evaluation_events':106147,'exposed_development':True,'prior_exclusions_checked':True})


def fit(c,rate_index):
    eta=c['positive_eta_grid'][rate_index];book=book_for(c);byid,_=inventory(c)
    rows=[];totals={m:0. for m in ('BASE','CACHE',*MODES)};n=0
    for fold,held in enumerate(c['folds']):
        saved=unpack(c['meta_priors'][fold]);stream=Stream(book,saved,MODES,eta,c['cache_lambda'])
        for identity in held:
            events=stream.document(byid[identity]['text'],log_scores=True);bits={m:-math.fsum(r[m] for r in events)/math.log(2) for m in totals}
            for m in totals:totals[m]+=bits[m]
            n+=len(events);rows.append({'id':identity,'fold':fold,'events':len(events),'bits':bits})
            progress('fit',eta=eta,completed=len(rows),events=n)
        del events,stream,saved;gc.collect()
    assert len(rows)==128 and n==181760
    write(OUT/f'FIT_{rate_index}.json',{'eta':eta,'events':n,'rows':rows,'total_bits':totals})


def choose_rates(c,fits):
    assert [f['eta'] for f in fits]==c['positive_eta_grid']
    assert all(f['events']==181760 for f in fits)
    reference=fits[0];expected=[(r['id'],r['fold'],r['events']) for r in reference['rows']]
    for f in fits:
        assert [(r['id'],r['fold'],r['events']) for r in f['rows']]==expected
        for m in ('BASE','CACHE'):
            assert abs(f['total_bits'][m]-reference['total_bits'][m])<1e-7
    selected={};table={}
    for mode in MODES:
        values=[(0.,reference['total_bits']['CACHE']/181760)]
        values.extend((f['eta'],f['total_bits'][mode]/181760) for f in fits)
        best=min(v for _,v in values)
        selected[mode]=min(eta for eta,value in values if value<=best+c['eta_tie_bpc'])
        table[mode]=[{'eta':eta,'train_oof_bpc':value} for eta,value in values]
    return selected,table


def select(c):
    fits=[json.loads((OUT/f'FIT_{i}.json').read_text()) for i in range(len(c['positive_eta_grid']))]
    for f in fits:
        for mode in ('BASE','CACHE',*MODES):
            assert abs(math.fsum(r['bits'][mode] for r in f['rows'])-f['total_bits'][mode])<1e-7
    eta,table=choose_rates(c,fits)
    write(OUT/'SELECT.json',{'eta':eta,'table':table,'rule':'minimum pooled OOF raw BPC; smallest eta within registered tolerance','evaluation_used':False})
    stream=Stream(book_for(c),unpack(c['final_prior']),MODES,eta,c['cache_lambda'])
    write(OUT/'MODEL.json',stream.model())


def evaluate(c):
    saved=unpack(c['final_prior']);book=book_for(c)
    model=json.loads((OUT/'MODEL.json').read_text());stream=Stream(book,saved,model['modes'],model['eta'],model['cache_lambda'],model['codec'])
    assert stream.model()==model
    docs=unpack(c['old_eval']);cached=unpack(c['old_cache_predictions']);rows=[]
    for j,d in enumerate(docs):
        scores=stream.document(d['text'],log_scores=True);logs={m:np.asarray([r[m] for r in scores]) for m in ('BASE','CACHE',*MODES)}
        prob={m:np.exp(lp) for m,lp in logs.items()}
        assert len(scores)==len(d['p0'])
        assert np.max(np.abs(prob['BASE']-d['p0']))<1e-12
        assert np.max(np.abs(prob['CACHE']-cached[d['id']]))<1e-12
        bits={m:-math.fsum(lp)/math.log(2) for m,lp in logs.items()}
        rows.append({'id':d['id'],'events':len(scores),'bits':bits})
        pack(OUT/f'EVAL_{j:03d}.pkl.gz',{'id':d['id'],'probabilities':prob,'log_probabilities':logs,'weights':stream.weights})
        progress('evaluate',completed=j+1,events=sum(r['events'] for r in rows))
    write(OUT/'EVAL.json',rows)


def audit(c):
    from independent import document
    sys.path.insert(0,str(ROOT/'_glim_research_reset_20261022'))
    from raw_audit_helpers import reference_probabilities
    saved=unpack(c['final_prior']);book=book_for(c);model=json.loads((OUT/'MODEL.json').read_text())
    fits=[json.loads((OUT/f'FIT_{i}.json').read_text()) for i in range(len(c['positive_eta_grid']))]
    eta,_=choose_rates(c,fits);assert eta==model['eta']==json.loads((OUT/'SELECT.json').read_text())['eta']
    docs=unpack(c['old_eval']);rows=json.loads((OUT/'EVAL.json').read_text())
    assert len(rows)==len(docs)==88
    maxima={'prior_probability':0.,'all_mode_probability':0.,'log_probability':0.,'weights':0.,'bits':0.}
    for j,(d,row) in enumerate(zip(docs,rows)):
        assert row['id']==d['id'] and row['events']==len(d['text'])+1
        emitted=unpack(OUT/f'EVAL_{j:03d}.pkl.gz');assert emitted['id']==d['id']
        prior=reference_probabilities(book,saved,d['id'],d['text'])
        maxima['prior_probability']=max(maxima['prior_probability'],float(np.max(np.abs(prior-d['p0']))))
        scores,weights=document(book,saved,d['text'],MODES,eta,c['cache_lambda'],log_scores=True)
        assert len(scores)==row['events']
        for mode in ('BASE','CACHE',*MODES):
            ref=np.asarray([r[mode] for r in scores]);actual=emitted['log_probabilities'][mode]
            maxima['log_probability']=max(maxima['log_probability'],float(np.max(np.abs(ref-actual))))
            maxima['all_mode_probability']=max(maxima['all_mode_probability'],float(np.max(np.abs(np.exp(ref)-emitted['probabilities'][mode]))))
            bits=-math.fsum(ref)/math.log(2)
            maxima['bits']=max(maxima['bits'],abs(bits-row['bits'][mode]),abs(bits+math.fsum(actual)/math.log(2)))
            if mode in weights:maxima['weights']=max(maxima['weights'],float(np.max(np.abs(weights[mode]-emitted['weights'][mode]))))
        assert maxima['prior_probability']<1e-12 and maxima['all_mode_probability']<1e-12
        assert maxima['log_probability']<1e-10 and maxima['weights']<1e-10 and maxima['bits']<1e-8
        progress('audit',completed=j+1,maxima=maxima)
    write(OUT/'AUDIT.json',{'status':'PASS','documents':88,'events':106147,'all_modes':list(MODES),'maxima':maxima,'selection_recomputed':True,'independent_train_scores_replayed':False})


def report(c):
    assert json.loads((OUT/'AUDIT.json').read_text())['status']=='PASS'
    docs=unpack(c['old_eval']);rows=json.loads((OUT/'EVAL.json').read_text())
    nobit=unpack(c['old_nobit_predictions']);counts=np.asarray([r['events'] for r in rows]);assert counts.sum()==106147
    scores={m:np.asarray([r['bits'][m] for r in rows]) for m in ('BASE','CACHE',*MODES)}
    scores['OLD_NO_BIT']=np.asarray([math.fsum(-math.log2(x) for x in nobit[d['id']]) for d in docs])
    assert [r['id'] for r in rows]==[d['id'] for d in docs]
    comparisons=[m for m in scores if m!='NATIVE'];assert len(comparisons)==9
    draws=np.random.default_rng(c['bootstrap_seed']).integers(0,len(rows),(c['bootstrap_draws'],len(rows)))
    result={}
    for mode in comparisons:
        delta=scores[mode]-scores['NATIVE'];point=float(delta.sum()/counts.sum())
        boots=delta[draws].sum(axis=1)/counts[draws].sum(axis=1)
        lower=float(np.quantile(boots,.05/len(comparisons)))
        result[mode]={'improvement_bpc':point,'simultaneous_lower':lower,'pass':bool(point>=c['minimum_gain_bpc'] and lower>0)}
    passed=all(r['pass'] for r in result.values())
    verdict='DEVELOPMENT_SIGNAL_REQUIRES_UNSEEN_CONFIRMATION' if passed else 'NO_GAIN_IN_REGISTERED_DEVELOPMENT_SCOPE'
    write(OUT/'RESULT.json',{'verdict':verdict,
        'bpc':{m:float(v.sum()/counts.sum()) for m,v in scores.items()},'comparisons':result,'events':106147,'documents':88,
        'exposed_development':True,'unseen_confirmation':False,'breakthrough':False,'stage_2_effect_gates_changed':False})
    lines=['# 온라인 오차교정 개발 결과', '',f'등록 개발 판정: {verdict}.',
        '감사 PASS 이후 생성한 원시 보고다. 최종 WATCH/HASH_AFTER와 루미·레드팀 사후검토를 함께 확인해야 한다.',
        '평가88문서106147사건은 반복 노출 개발자료다. 미노출 확인·독립 재현·Transformer 비교는 없다.', '',
        '| 모델 | 전체 원문 BPC |','|---|---:|']
    lines.extend(f'| {m} | {float(v.sum()/counts.sum()):.9f} |' for m,v in scores.items())
    lines.extend(['','| 대조 | Native 개선 BPC | 동시 하한 | 관문 |','|---|---:|---:|---|'])
    lines.extend(f'| {m} | {r["improvement_bpc"]:.9f} | {r["simultaneous_lower"]:.9f} | {r["pass"]} |' for m,r in result.items())
    lines.extend(['','선정 학습률은 SELECT.json과 MODEL.json을 따른다. η=0은 해당 모드에서 적응을 채택하지 않았다는 뜻이다.',
        '전체 장부가 아닌 추가 W만 고정 크기다. 학습 특징 차원·상관·유효 갱신량이 완전히 같지는 않다.',
        '총비용의 계측 범위와 미계측 비용은 감독 종료 후 TOTAL_COST.json/WATCH.json을 따른다. 공동 실행 시간은 모드별 독립 비용이 아니다.',
        '', '| 순차 단계 | 상태 |','|---|---|','| ① 비트 표현·기본 연산 | 기존 완료 |',
        '| ② 관계 학습·선택 | 구현2/2·효과0/2; 사후검토 전 변경 없음 |',
        '| ③ LM 통합 | 선행 관문 대기 |','| ④ 구조·총비용 이득 | 선행 단계 대기 |',
        '| ⑤ 일반화·확장 | 선행 단계 대기 |','| ⑥ Transformer 초과 | 선행 단계 대기 |',
        '', '전체 달성률 산정불가. 이 후보의 종료는 지속 연구 GOAL의 완료가 아니다.'])
    with (OUT/'REPORT.md').open('x',encoding='utf-8') as f:f.write('\n'.join(lines)+'\n')


def main():
    c=contract();stage=sys.argv[1]
    if stage=='prepare':prepare(c)
    elif stage=='fit':fit(c,int(sys.argv[2]))
    elif stage=='select':select(c)
    elif stage=='evaluate':evaluate(c)
    elif stage=='audit':audit(c)
    elif stage=='report':report(c)
    else:raise ValueError(stage)
    contract()
    print(json.dumps({'completed':stage,'cpu':time.process_time()}))


if __name__=='__main__':main()
