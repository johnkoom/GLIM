"""Serialize deployment states and report; no additional fit or evaluation."""
import json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
def load(n):return json.loads((HERE/n).read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(n,v):
    with (HERE/n).open('x',encoding='utf8') as f:json.dump(v,f,ensure_ascii=False,separators=(',',':'))
r=load('RESULT.json');lock=load('MODEL_LOCK.json');audit=load('INDEPENDENT_AUDIT.json');m=load('MANIFEST.json');post=load('POSTHOC_RESULT.json')
assert audit['status']=='PASS';last=r['scales'][-1];s=lock['scales']['65536'];model=s['model']
write('DEPLOY_STRONG.json',dict(counts=load('COMMON_COUNTS.json')['65536'],config=s['cal_config']['config']))
write('DEPLOY_PARENT.json',{k:model['parent'][k] for k in ('mode','indices','bits','counts','totals')})
basebytes=(HERE/'DEPLOY_STRONG.json').stat().st_size;parentbytes=(HERE/'DEPLOY_PARENT.json').stat().st_size;codebytes=(HERE/'TRUE58_CODEBOOK.bin').stat().st_size
costs={}
for name,gt in s['gates'].items():
    gate=dict(mode='RUN',eta=gt['eta'],alpha=gt['alpha']);extra=0;cells=sum(len(x) for x in model['parent']['counts'])
    if name!='PARENT':
        payload=dict(partition=name[6:],**model['children'][name])
        if name=='CHILD_HASH':payload.update(thresholds=s['hash_thresholds'],seed=97502,multiplier=1099511628211)
        write('DEPLOY_'+name+'.json',payload);extra=(HERE/('DEPLOY_'+name+'.json')).stat().st_size
        cells+=sum(len(x) for x in payload['counts'])
    write('GATE_'+name+'.json',gate);gb=(HERE/('GATE_'+name+'.json')).stat().st_size
    costs[name]=dict(parent_and_child_nonzero_cells=cells,extra_child_bytes=extra,gate_bytes=gb,total_model_bytes=basebytes+parentbytes+codebytes+extra+gb)
write('STATE_COSTS.json',dict(strong_bytes=basebytes,parent_bytes=parentbytes,codebook_bytes=codebytes,models=costs,
      note='Actual compact JSON and uint64 codebook. Parent4 plus child12 retained. Input, runtime, source and fit temporaries separate. No inference speed measurement.'))
watch=[load(f'WATCH_{i:02d}_{name}.json') for i,name in ((1,'prepare'),(2,'run'),(3,'audit'))];seconds=sum(x['seconds'] for x in watch)
assert seconds<360 and all(x['exit_code']==0 and not x['stopped_for'] for x in watch)
assert all(sha(Path(p))==v for p,v in load('START.json')['protected'].items())
table='\n'.join(f"| {x['actual_train_chars']:,} | {x['scores']['PARENT']['bpc']:.6f} | {x['scores']['CHILD_RUN']['bpc']:.6f} | {x['comparisons']['PARENT']['gain_bpc']:+.6f} | {'PASS' if x['comparisons']['PARENT']['pass_gate'] else '効果 크기 미달'} |" for x in r['scales']).replace('効果','효과')
comparisons='\n'.join(f"| {name} | {last['scores'][name]['bpc']:.6f} | {last['comparisons'][name]['gain_bpc']:+.6f} | [{last['comparisons'][name]['ci95'][0]:+.6f}, {last['comparisons'][name]['ci95'][1]:+.6f}] | {'PASS' if last['comparisons'][name]['pass_gate'] else '효과 크기 미달'} |" for name in ('STRONG','PARENT','CHILD_HASH','CHILD_FREQ'))
dataset='\n'.join(f"| {name} | {len(v['documents'])} | {v['paragraphs']} | {v['raw_scalars']:,} |" for name,v in m['splits'].items())
gates='\n'.join(f"| {st['actual_train_chars']:,} | {' / '.join(map(str,st['gates']['PARENT']['eta']))} | {' / '.join(map(str,st['gates']['CHILD_RUN']['eta']))} |" for st in lock['scales'].values())
costtable='\n'.join(f"| {name} | {v['extra_child_bytes']:,} | {v['parent_and_child_nonzero_cells']:,} | {v['total_model_bytes']:,} |" for name,v in costs.items())
report=f'''# 진행 상태별 후속 관계: 작은 양성, 규모에 따른 추가 이득은 감소

2026-09-10. CPU 진단·독립 감사 완료. **같은 관계의 사용량만 배우던 방식에 진행 상태별 후속 카운트를 추가했더니, 새 문서에서 추가 개선이 남았다. 최대 규모 개선은0.005959BPC이며, 작은 두 규모는 사전0.01 문턱을 통과했다.**

## 단계도에서 이번에 구현한 것

③ 문맥별 사용량 선택에서 ④ 문맥별 관계 학습의 가장 작은 부품으로 넘어갔다. 이전에 골랐던 canonical58 bit10/bit15의 네 갈래를 유지하며, 각 갈래 안에서 과거 연속 한글 수2/3/4+에 따른 **서로 다른 완성 후속 문자 빈도**를 배웠다.

진행 길이는 숫자·공백·기호 등에서 리셋되는 과거 상태이며, 품사·형태소·의미 역할이 아니다. 단어·장문 관계를 배우는 전체④가 완료됐다고 표시하지 않는다.

PARENT는 기존4분기 관계를 공유한다. CHILD_RUN은 진행 상태3×비트4의12개 하위 관계를 추가한다. 적은 관측에서도 부모 관계를 사용할 수 있도록 각 child를32개 의사관측의 parent 분포로 평활한다. 부모4개를 유지하므로 총분포노드는16개다. 부모공유와평활의독립기여나최적성은이번에검사하지않았다.

추가 카운트 수 자체의 효과를 구분하기 위해 CHILD_HASH와 CHILD_FREQ도12개 하위 관계를 갖게 했다. 모든 보조 모델은 동일한 RUN 세 범주별로 사용량eta를 배운다. 즉 대조 모델도 진행 상태에 따른 사용량 조절을 할 수 있으며, 하위 관계를 구분하는 조건이 다르다.

HASH는 과거원문누적값을 세구간으로나눈 대조다. TRAIN RUN의기대비율에맞췄지만 정확shuffle이나언어정보완전제거는아니다. FREQ는해당fit문서에서의실제두글자문맥빈도0/1~3/4+를쓴다. 학습중0회문맥분기는비어있어그분기는parent로되돌아간다.

## 새로운 문서와 학습 순서

| 분할 | 문서 | 문단 | 원문 글자 |
|---|---:|---:|---:|
{dataset}

기존 selector/soft-rules/natural-pair/residual-condition/progress-gate의 문서ID와 정확 비공백 문단을 제외했다. 새 분할 사이의 정확 중복도0이다. 모든 과거 실험과 유사문장까지 제거한 것은 아니다. 같은 국립국어원 뉴스 member의 새 분할이며, 이전 보고서와 절대BPC를 직접 비교하지 않는다.

전체 원문16,998자를 분모로 점수화했다. EOS135개 비용은 별도로 기록했다. 태그·비한글을 제거하거나 문단에 구분자를 삽입하지 않았다. 과거 두 글자가 모두 한글인7,247자만 보조분포 적용 위치이고, 그 밖은 STRONG과 같다.

각 whole-document prefix의 TRAIN문서를 두fold로 나눠 다른fold 카운트로 OOF오류를 계산했다. 공통STRONG33설정을 고르고, 각 모델의RUN세범주eta를 같은6값에서 선택했다. fullTRAINrefit후 CAL에서 공통STRONG 및 동일alpha4값을 고르고 모든모델을잠근뒤TEST를열었다. alpha는이번모든모델에서1이었다.

## 주요 결과

| 학습 글자 | PARENT | CHILD_RUN | 추가 개선BPC | 등록 주효과 조건 |
|---|---:|---:|---:|---|
{table}

작은 두 규모의PASS는 보존한다. 추가 개선은0.012238→0.011581→0.009474→0.005959로 작아졌다. 네 규모는 같은TEST10문서를 쓴다. 독립 재현/지속확장법칙으로 주장하지 않는다. 최종공통보정설정도 규모에따라달랐다. OOF는모두beta64/rho0.25/P0, CAL은순서대로(64,0.25),(64,0.125),(16,0.25),(16,0.25)이다.

최대 CHILD_RUN 원문BPC는 **5.378479**다. 아래는 비교대상에서 CHILD_RUN을뺀값으로양수가개선이다. 문서bootstrap2000회seed97503,다중비교보정없음.

| 비교 대상 | BPC | CHILD_RUN 개선BPC | 95%문서 구간 | >=0.01 및 하한>0 |
|---|---:|---:|---|---|
{comparisons}

같은 수의 하위 관계를 가진 HASH/FREQ보다 좋았다는 결과는 이번 진행 상태 분할의 제한된 근거다. 다만 표현대조TRUE/JAMO/ID/SHUFFLE을독립학습하지않았으므로58비트고유우위라고하지않는다. STRONG대비0.032435를상태별관계추가만의효과로쓰지않고,직접비교PARENT대비0.005959를사용한다.

## 관계와 사용량을 구분한 해석

| 학습 글자 | PARENT eta:2 / 3 / 4+ | CHILD_RUN eta:2 / 3 / 4+ |
|---|---|---|
{gates}

주비교는 관계분포 변경과 해당분포에맞춘사용량학습을함께포함한다. 최대규모에서추가절약101.299380bits중94.450620bits는4글자이상뒤에서,6.848760bits는2글자뒤에서나왔다. 3글자뒤는두모델모두사용량0이어서차이가없다. 관측하지못한두글자문맥에서48.910400bits,관측문맥에서52.388980bits를추가절약했다.

주결과후 별도사후계약으로 최대두모델의잠긴사용량을교차적용했다. 재학습·재보정·주결과교체는없었다.

| 분포와 사용량 조합 | 원문BPC | PARENT 대비개선 |
|---|---:|---:|
| 원래PARENT | 5.384438 | 0 |
| PARENT분포 + CHILD_RUN사용량 | 5.388614 | −0.004175 |
| CHILD_RUN분포 + 원래PARENT사용량 | 5.375492 | +0.008947 |
| 원래CHILD_RUN | 5.378479 | +0.005959 |

사용량만새것으로바꾸면이표본에서는악화됐고,관계분포만바꿔도개선됐다. 따라서관계분포변경의기여와일치하는기계적대조가있다. 기존사용량을쓴사후조합이주후보보다0.002987BPC좋았으나,TEST를보고발견한조합을새승자로채택하지않는다. 사용량학습의일반화오차도함께남긴다. 이표는새로운확증시험이아니다.

## 검증과 비용

별도Counter·접두문자열검사·양수혼합식으로64개의eta/alpha선택, OOF/CAL설정, parent/child카운트, TEST확률342,660개,문서합계/bootstrap/위치·관측여부분해를확인했다. 최대확률오차3.33e−16,총bits오차1.40e−9였다. 전체Unicode확률은관측출력과미관측한글/기타집단의정확합으로검사해최대정규화오차1.11e−15였다.

child분기메타데이터를고정한shard합산이정확히원래카운트와같았다. 독립fit된FREQ모델이나선택완료모델끼리그대로합성가능하다는주장은아니다. 문서분할/fold정확중복0,원본보호해시불변.

CPU child외부경과는준비{watch[0]['seconds']:.3f}초,주실행{watch[1]['seconds']:.3f}초,독립감사와고정사용량대조{watch[2]['seconds']:.3f}초,총**{seconds:.3f}초**다. 준비peak commit{watch[0]['peak_pagefile_bytes']:,}B는512MiB한도,실행{watch[1]['peak_pagefile_bytes']:,}B/감사{watch[2]['peak_pagefile_bytes']:,}B는192MiB한도내다. 문서·완료메타데이터는별도다.

실제compactJSON STRONG은{basebytes:,}B,parent는{parentbytes:,}B,실제uint64코드북은{codebytes:,}B다.

| 모델 | 추가child bytes | parent+child 비영카운트셀 | 공통·코드북·gate포함총bytes |
|---|---:|---:|---:|
{costtable}

child가품질을조금개선하면서저장량을추가했다. 코드/해석기·원문·학습임시공간은별도이며실행peak는watchdog으로측정했다. 처리량·전력·같은품질의비용우위는미측정이다. GPU·외부모델·봉인계열재실행은없었다.

## 이번 단계의 판정

| 분야 | 상태 |
|---|---|
| 진행 상태별 서로 다른 후속 관계 학습 | 구현·독립감사완료 |
| 사용량조절기존방식위추가효과 | 작은양성,작은두규모문턱통과 |
| 최대규모주효과문턱 | 0.005959로미달 |
| 규모에따른추가효과 | 이번경로에서는감소 |
| 상태별관계의일부품 | 보존검토가능 |
| 단어·장문관계및비트연산효율로확장 | 이번범위에서실행하지않음 |

이번에확인한것은단순사용량을넘어상태별후속분포를배우는부품의양성이다. 이어지는설계에서는짧은진행길이를세분화하는것만반복하기보다,구체적으로어떤문맥관계를보존·공유할지와추가저장비용을함께정해야한다. 이완료기록은새확대실행이나주목표완료를선언하지않는다.

근거: [계약](D:/글림파일들/_glim_progress_relation_20260910/CONTRACT.md), [모델잠금](D:/글림파일들/_glim_progress_relation_20260910/MODEL_LOCK.json), [원시결과](D:/글림파일들/_glim_progress_relation_20260910/RESULT.json), [독립감사](D:/글림파일들/_glim_progress_relation_20260910/INDEPENDENT_AUDIT.json), [사후고정사용량대조](D:/글림파일들/_glim_progress_relation_20260910/POSTHOC_RESULT.json), [상태비용](D:/글림파일들/_glim_progress_relation_20260910/STATE_COSTS.json).
'''
path=ROOT/'GLIM_진행상태별_후속관계학습_자연CPU결과_2026-09-10.md'
with path.open('x',encoding='utf8') as f:f.write(report)
artifacts={p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in HERE.iterdir() if p.is_file()};size=sum(v['bytes'] for v in artifacts.values());assert size<32*1024**2
write('COMPLETION.json',dict(status='COMPLETE_PROGRESS_RELATION_CPU',scientific='LIMITED_SIGNAL',primary_gate=last['comparisons']['PARENT']['pass_gate'],
      parent_gain_bpc=last['comparisons']['PARENT']['gain_bpc'],experiment_child_seconds=seconds,metadata_time_separate=True,
      source_unchanged=True,report=str(path),report_sha256=sha(path),artifacts=artifacts,artifact_bytes_before_completion=size))
print(json.dumps(dict(report=str(path),costs=costs,child_seconds=seconds,bytes=size),ensure_ascii=False))
