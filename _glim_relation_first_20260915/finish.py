import hashlib,json
from collections import Counter,defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');lock=load('MODEL_LOCK.json');a=load('INDEPENDENT_AUDIT.json');start=load('START.json')
assert a['status']=='PASS_INDEPENDENT_COUNTS_LABELS_TREES_PREDICTIONS'
for p,h in start['protected'].items():assert sha(Path(p))==h
for p,h in start['code'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract']
w=[load('WATCH_01_run.json'),load('WATCH_02_audit.json')]
assert all(x['exit_code']==0 and not x['stopped_for'] for x in w)
seconds=sum(x['seconds'] for x in w);peak=max(x['peak_working_set_bytes'] for x in w);commit=max(x['peak_pagefile_bytes'] for x in w)
assert seconds<240 and max(peak,commit)<256*1024**2
raw=[json.loads(s) for s in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
dis=set(lock['discovery_documents']);texts=[set(x['text'] for x in raw if (x['document_id'] in dis)==b and x['text'].strip()) for b in [True,False]]
overlap=len(texts[0]&texts[1])
counts=Counter(lock['train_labels'].values());rep=load('REPEAT.json');families=[]
for y in lock['families']:
    rr=[x for x in rep if x['expected']==y];right=[x for x in rr if x['observed']==y]
    families.append({'output':y,'display':'공백' if y==32 else chr(y),'training_contexts':counts[y],'confirmation_contexts':len(rr),
                     'same_preference_contexts':len(right),'same_preference_distinct_last_characters':len({x['h'][1] for x in right}),
                     'confirmed_context_examples':[''.join(map(chr,x['h'])) for x in right]})
diag={'family_breakdown':families,'nonblank_exact_paragraph_overlap':overlap,'interpretation':'conditional next-character preference labels; not complete relation distributions or raw BPC'}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
familyrows='\n'.join(f"| {x['display']} | {x['training_contexts']} | {x['confirmation_contexts']} | {x['same_preference_contexts']} | {x['same_preference_distinct_last_characters']} |" for x in families)
score=r['transfer']['scores']
scorerows='\n'.join(f"| {n} | {s['accuracy']*100:.2f}% | {s['macro_recall']*100:.2f}% |" for n,s in score.items()) if r['transfer']['contexts'] else '| 없음 | — | — |'
report=ROOT/'GLIM_후속관계_우선발견과_비트규칙전이_진단_2026-09-15.md'
report.write_text(f'''# 후속 관계 우선 발견과 비트 규칙 전이 진단

2026-09-15 · 실행 완료 · 독립 검산 PASS.
반복성 판정 **{r['repetition']['status']}**, 구조 전이 판정 **{r['transfer']['status']}**.

## 결론

자모 유사성 없이 원문 후속 경험부터 묶었으나 현재 조건에서는 공백과 ‘는’ 두 가족만 남았다.
반복성 기준은 미달이고, 구조 전이는 필요한 관계 종류가 부족했다. TRUE의 섞은 비트 대비
macro recall 양성은 기록하지만 단순 다수 기준선 대비 차이가 사전 효과 문턱에 못 미쳤다.
전체문자 예측이 아닌 조건부 선호 라벨 분류이므로 BPC 개선으로 해석하지 않는다.

## 이번 검사의 단위

기존 TRAIN51문서66,248자만 읽었다. 발견26문서 {r['discovery_characters']:,}자,
확인25문서 {r['confirmation_characters']:,}자로 나눴다. 문서 중복0, 비어 있지 않은 정확 문단 중복{overlap}.
관계는 두 완성글자 문맥 h=(a,b)가 마지막 글자 b만 같은 다른 문맥보다 어떤 완성 후속 y를
더 선호하는지로 정의했다. 문맥4사건/2문서, 후속2사건/2문서, 보정한 선호비2배 조건을 사용했다.
이는 전체 후속분포나 의미 관계의 완전한 표현이 아니다. 발견자료에서 각 문맥의 가장 강한 선호 하나를 택했다.

정확문맥을 hash로0/1 분리해 가족 선택과 규칙 학습은 발견문서/문맥0만 사용했다.
가족당6문맥/서로다른 마지막글자3개 조건으로 최대16가족을 허용했으나2개만 충족했다.
발견문서 전체 신뢰문맥 {r['discovery_reliable_contexts']}개 중 선호문맥 {r['discovery_preference_contexts']}개,
선정 가족의 학습문맥은46개. 모델잠금 후 확인문서의 선호라벨을 만들었다.
원문 입력은 분할 준비를 위해 읽었지만 확인문서의 선호 통계/라벨은 잠금 전 학습에 쓰지 않았다.
CAL/TEST 및 다른 새 평가문서는 읽지 않았다. 반복된 연구의 기존 TRAIN 내부 개발 진단이다.

## 1. 다른 문서에서도 관계가 반복됐나

| 후속 | 학습 문맥 | 확인 가능한 문맥 | 동일 선호 재현 | 재현 문맥의 서로 다른 마지막 글자 |
|---|---:|---:|---:|---:|
{familyrows}

28개 확인 문맥 중15개(53.57%)가 같은 선호를 보였다. 마지막 글자와 관측량 구간을 맞춰
라벨을 옮긴 대조는12개(42.86%). 차이는+10.71%p지만 사전 재현율60%와3가족 반복 조건에 미달.
대조에서 실제 문맥이 바뀐 것은9/28, 라벨까지 바뀐 것은6/28이라 약한 음성대조다.
남은18개 원래 문맥은 확인문서에서4사건/2문서 조건이 부족해 재현율 분모에서 제외했다.
확인 가능한 문맥에서 선호가 없거나 다른 후속을 선호하면 실패로 셌다.
두 가족만 발견됐으므로3가족 반복 문턱은 이 입력/선정결과로 충족될 수 없었다.

공백 선호의 반복 사례에는 ‘각각’, ‘경우’, ‘동안’, ‘주요’, ‘최대’ 등이 있다.
‘는’ 선호는 확인 가능한 문맥 중 ‘겠다’ 한 문맥에서만 재현됐다.
따라서 여러 문맥에 걸친 반복은 주로 단어 경계를 잡은 결과이며 다양한 관계 규칙의 재현은 아니다.

## 2. 비트 규칙이 다른 문맥으로 옮겨졌나

각 문맥의 두58비트 코드를 연결하고 최대깊이3, 잎당4문맥, class균형 가중 Gini로 짧은 분류규칙을 배웠다.
TRUE와 SHUFFLE는 같은 후보116비트/같은학습문맥/최대8잎이며 실제 둘 다5잎이었다.
SHUFFLE은 발견자료의 문자빈도 구간 안에서 코드북을 치환했다. 11,172글자 중11,171개가 바뀌었다.
다수 기준선은 발견 학습라벨에서 가장 많은 공백을 항상 출력했다.
범용 트리 알고리즘을 쓰며 이를 새로운 GLIM 연산의 발명으로 부르지 않는다.

확인문서/문맥1에서 독립 선호조건을 만족하고 고정된 두 가족에 속하는63개 문맥을 평가했다.
학습문맥과 정확문맥 중복0. 공백56개/‘는’7개로 불균형하다.
확인문서/문맥1의 전체 선호문맥211개 중148개는 선정 가족 밖이라 이 평가에서 제외됐다.
즉 이 점수는 제한된 두 라벨의 분류 점수이지 전체문맥 일반화 점수가 아니다.

| 입력/기준 | 문맥별 정확도 | 가족별 재현율 평균(macro recall) |
|---|---:|---:|
{scorerows}

TRUE는 공백38/56, ‘는’3/7; SHUFFLE는 공백39/56, ‘는’1/7을 맞혔다.
TRUE의 macro는 SHUFFLE보다+13.39%p, 다수 기준선보다+5.36%p.
관계4종 이상 조건을 충족하지 못했고 다수 대비+10%p 효과 문턱에도 못 미쳤다.
표본 조건 미달을 우선해 INCONCLUSIVE_SAMPLE로 기록한다. 단일 코드치환 seed의 작은 비교라
비트 구조의 고유 우위를 확정할 수 없다. 일반 정확도는 오히려 공백 다수 기준선이 더 높다.

## 해석과 다음 질문

맞는 사실: 글자 모양으로 먼저 묶지 않아도 반복되는 후속 선호는 일부 찾을 수 있었다.
이번 진단은 공백 위주로 좁아졌고 ‘는’ 가족은 문서 간 반복이 약했다.
선호 하나로 만든 작은 분류 과제에서 비트는 섞은 코드보다 macro가 좋았지만 충분한 성공 증거는 아니다.

틀린 확대: 한글 두 글자 문맥의 모든 관계가 공백/‘는’뿐이라는 결론, 모든 의미 관계가 없다는 결론,
새 GLIM 알고리즘이 성능을 높였다는 결론은 이 결과에서 나오지 않는다.
문맥 길이, 표본 수, 최소반복조건, 단일 최고선호 라벨로의 축약이 함께 작용했고 원인을 하나로 특정하지 못했다.

다음 설계 질문: 전체 후속분포와 단어·구절 단위 조건을 살펴, 이번 단일 글자 선호 진단에서
빠진 관계가 어디에 있는지부터 구분해야 한다. 같은 두 라벨에서 비트 규칙의 깊이나 seed를 늘리는 것은
이번에 드러난 관계 종류 부족을 해결하지 않으므로 반복하지 않는다.

## 검산과 비용

독립 원문 triple Counter/유리수 선호비로 라벨·가족·대조·분할을 재계산했다.
Unicode 역할 분해로 모든11,172 canonical코드를 검산했고, 분류트리 후보분기394개를
별도의 유리수 Gini로 확인했다. 학습46문맥, 반복28문맥, 전이63문맥의 예측189개 모두 일치.
보호 입력/encoder/목표/실행코드 hash 불변. 준비에서 고정한 계약을 결과에 맞춰 변경하지 않았다.
주진단·감사 경과 합 {seconds:.6f}초, peak working set {peak:,}B/commit {commit:,}B,
누적240초/각256MiB 이내 완료. GPU/외부 모델/추가 seed 없음. 속도·압축 이점 비교는 미측정.

근거: [계약](D:/글림파일들/_glim_relation_first_20260915/CONTRACT.md),
[결과](D:/글림파일들/_glim_relation_first_20260915/RESULT.json),
[독립 검산](D:/글림파일들/_glim_relation_first_20260915/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 진행 중 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 비트 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

조건부 분류 진단을 전체 예측의 주요 채택 효과로 세지 않는다. 전체 평균 달성률 없음.
''',encoding='utf8')
done={'status':'COMPLETE_RELATION_FIRST_DIAGNOSTIC','repetition_status':r['repetition']['status'],'transfer_status':r['transfer']['status'],
      'report':str(report),'report_sha256':sha(report),'elapsed_child_seconds':seconds,'stage2_percent':83,
      'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'status':done['status'],'seconds':seconds,'diagnosis':diag},ensure_ascii=False))
