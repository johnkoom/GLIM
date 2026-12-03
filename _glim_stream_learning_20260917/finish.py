import hashlib,json,math
from pathlib import Path
from collections import defaultdict
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');audit=load('INDEPENDENT_AUDIT.json');lock=load('MODEL_LOCK.json');start=load('START.json')
assert audit['status']=='PASS_INDEPENDENT_PREQUENTIAL_REPLAY'
for p,h in start['protected'].items():assert sha(Path(p))==h
for p,h in start['code'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract']
ws=[load('WATCH_01_run.json'),load('WATCH_02_audit.json')]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws);commit=max(w['peak_pagefile_bytes'] for w in ws)
assert seconds<240 and max(peak,commit)<256*1024**2
b=r['bpc'];doc=load('DOCUMENT_SCORES.json')
docg={n:{d:vs[n]['raw']-vs['TRUE_LIVE']['raw'] for d,vs in doc.items()} for n in b if n!='TRUE_LIVE'}
signs={n:{'positive':sum(x>1e-9 for x in ds.values()),'negative':sum(x< -1e-9 for x in ds.values()),'zero':sum(abs(x)<=1e-9 for x in ds.values())} for n,ds in docg.items()}
half=[{'characters':0,'bits':{n:0.0 for n in b}} for _ in range(2)];index=0
for e in load('PREDICTIONS.json'):
    if e['y']==0x110000:continue
    part=half[int(index>=r['raw_characters']//2)];part['characters']+=1;index+=1
    for n,p in e['probabilities'].items():part['bits'][n]-=math.log2(p)
for part in half:part['bpc']={n:v/part['characters'] for n,v in part['bits'].items()}
rows=[json.loads(s) for s in (ROOT/'_glim_relation_replication_20260912/TRAIN.jsonl').read_text(encoding='utf8').splitlines()]
warm=set(lock['warm_documents']);tp=[{r['text'] for r in rows if (r['document_id'] in warm)==side and r['text'].strip()} for side in [True,False]]
oldmargin=b['BASE_FROZEN']-b['TRUE_FROZEN'];newmargin=b['BASE_LIVE']-b['TRUE_LIVE']
diag={'document_gain_bits':docg,'document_signs':signs,'raw_halves':half,'exact_nonblank_paragraph_overlap':len(tp[0]&tp[1]),
      'base_learning_gain':b['BASE_FROZEN']-b['BASE_LIVE'],'true_learning_gain':b['TRUE_FROZEN']-b['TRUE_LIVE'],
      'fixed_credit_count_update_gain':b['TRUE_FROZEN']-b['TRUE_FIXED_CREDIT'],
      'structural_margin_frozen':oldmargin,'structural_margin_live':newmargin,'difference_in_differences':newmargin-oldmargin,
      'warm_state_json_bytes':(HERE/'WARM_STATE.json').stat().st_size,'final_state_json_bytes':(HERE/'FINAL_STATE.json').stat().st_size,
      'code_and_lock_json_bytes':(HERE/'MODEL_LOCK.json').stat().st_size}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
metrics='\n'.join(f"| {n} | {v:.9f} | {v-b['TRUE_LIVE']:+.9f} |" for n,v in b.items())
halves='\n'.join(f"| {i+1} | {p['characters']} | {p['bpc']['BASE_LIVE']:.6f} | {p['bpc']['TRUE_LIVE']:.6f} | {p['bpc']['SHUFFLE_LIVE']:.6f} |" for i,p in enumerate(half))
report=ROOT/'GLIM_비트프레임흐름_관측후_온라인관계학습_진단_2026-09-17.md'
report.write_text(f'''# 비트 프레임 흐름에서 관측 후 온라인 관계 학습

2026-09-17 · 실행 완료 · 독립 검산 PASS · **LIMITED_ONLINE_LEARNING_SIGNAL**.

## 결과

흐르는 한글 프레임으로 예측한 뒤 실제 다음 글자가 오면 관계 빈도를 갱신하는 방식이
동결 모델보다 {r['gains_true_live']['TRUE_FROZEN']:.9f} BPC 개선됐다.
같이 온라인 학습하는 비트 관계 없는 BASE보다 {r['gains_true_live']['BASE_LIVE']:.9f} BPC,
섞은 비트 SHUFFLE보다 {r['gains_true_live']['SHUFFLE_LIVE']:.9f} BPC 개선됐다.
온라인갱신 양성 문턱+.01 통과. 비트추가 문턱은 SHUFFLE 대비+.01에 미달.
신뢰도를 warmup 이후 계속 갱신하는 효과는 -0.000089001 BPC로 양성이 없었다.

| 방식 | 원문 BPC | TRUE_LIVE 대비 추가 손실 |
|---|---:|---:|
{metrics}

BASE_LIVE와 TRUE_LIVE 등의 EOS는 {r['eos_bits']['TRUE_LIVE']:.9f}bits,
동결 방식은 {r['eos_bits']['TRUE_FROZEN']:.9f}bits. EOS를 원문 BPC의 글자 분모에 섞지 않았다.
완성출력의 원문/비한글/미등록/EOS 확률은 모두 양수 정규화 혼합식으로 계산했다.

## 무엇을 실제로 학습했나

한글은 canonical58비트를 순서대로 decoder에 넣고 완성된58비트 프레임을 글자로 복원한다.
프레임이 완성되기 전에는 decoder 상태만 바뀌고 관계 장부는 아직 갱신하지 않는다.
그 글자에 배정했던 사전 확률을 채점한 뒤, 그 글자를 출력으로 하는 문맥 관계 빈도와
해당 비트분기의 예측 신뢰도를 갱신한다. 다음 예측에 새 장부가 사용된다.
추가 사람 라벨/embedding/역전파/GPU가 없다. **문자 프레임 단위 온라인 학습**이며 bit마다
오차를 역전파하거나 글자 경계 없이 원시 bit를 생성하는 모델은 아니다.

학습장부는 global/직전글자/직전두글자의 완성출력 카운트 및 HH전체/4비트분기 출력 카운트다.
TRUE는 기존 부품에서 확인했던 older bit10/newer bit15의 고정분기.
고정된 분기 안에서 출력 관계 빈도가 갱신되고, 각 분기의 관계후보 대 BASE 우도비가 누적된다.
따라서 관계주소 자체를 새로 발명하는 학습까지 구현된 것은 아니다.
두 전문가의 누적 우도 혼합은 범용 온라인 기법이며 새 GLIM 수학으로 주장하지 않는다.

BASE는 unigram→직전글자→정확2글자의 정규화 혼합. 관계 후보는4분기 후속분포를 .25비율로
직전글자 prior에 섞고 같은 정확문맥 통계로 보정한다. 모든 계수와 두 비트는 실행 전 고정했다.
TRUE_FIXED_CREDIT는 TRUE_LIVE와 같은 관계빈도를 관측후 갱신하면서 warmup 신뢰도만 유지한다.
TRUE_FROZEN은 warmup 이후 빈도와 신뢰도를 모두 동결한다.

## 개선 원인의 분리

신뢰도를 고정하고 관계빈도만 갱신해도 동결 대비
{diag['fixed_credit_count_update_gain']:.9f} BPC 개선됐다. 이번 흐름의 이득은 빈도 갱신만으로도 설명되며,
추가 신뢰도 갱신의 이점은 보이지 않았다. 후자는 -0.000089001 BPC 차이여서 강한 악화 주장도 하지 않는다.

비트 없는 BASE 자체도 온라인 갱신으로 {diag['base_learning_gain']:.9f} BPC 개선됐다.
TRUE의 BASE대비 우위는 동결시 {oldmargin:.9f}, 온라인시 {newmargin:.9f} BPC다.
우위 변화는 {newmargin-oldmargin:+.9f} BPC이므로 **온라인화가 GLIM의 상대우위를 더 키웠다**는 주장은 틀리다.
동결대조는 추가관측 학습량이 다르며 동예산 효율 비교가 아니다.

TRUE_LIVE가 BASE_LIVE보다 좋은 문서 {signs['BASE_LIVE']['positive']}개/나쁜 문서 {signs['BASE_LIVE']['negative']}개/
동률 {signs['BASE_LIVE']['zero']}개. SHUFFLE대비 {signs['SHUFFLE_LIVE']['positive']}개 양수/
{signs['SHUFFLE_LIVE']['negative']}개 음수. 문서가 진행될수록 과거 문서가 장부에 들어가므로
서로 독립인25개의 고정모델 평가로 해석하지 않는다.

| 순차평가 원문 절반 | 글자 | BASE_LIVE BPC | TRUE_LIVE BPC | SHUFFLE_LIVE BPC |
|---|---:|---:|---:|---:|
{halves}

전후반은 입력내용도 다르므로 이 표만으로 학습기울기나 규모확장 우위를 주장하지 않는다.
마지막 TRUE의4분기 신뢰도는 {r['final_weights']['TRUE']}.
여러 가중치가 warmup부터 이미0/1근처여서 누적신뢰도가 거의 고정되는 현상도 기록한다.
이를 결과 뒤에 clip/망각/학습률 조정으로 바꾸지 않았다.

## 입력과 비교의 범위

기존TRAIN51문서66,248자만 사용. warmup26문서32,355자/32,633사건,
순차평가25문서33,893자/34,191사건. 문단마다 문맥을 초기화하되 학습장부는 이어간다.
문서중복0, 비어있지 않은 정확문단중복{diag['exact_nonblank_paragraph_overlap']}.
이미 연구한 TRAIN내 개발진단이다. 기존CAL/TEST는 읽지 않았지만 독립 새 테스트도 아니다.
평가중 한 글자의 정답은 그 글자 채점후 학습되며 이후 예측에 반영되는 prequential 계약이다.
모델동결 held-out BPC와 직접 비교하지 않는다.

SHUFFLE은 전체 한글의 canonical코드를 한 seed로 순환치환한 동일4분기 대조다.
최종 분기점유 TRUE={r['final_branch_counts']['TRUE']}, SHUFFLE={r['final_branch_counts']['SHUFFLE']}.
빈도분포까지 동일하지 않다. 작은 TRUE-SHUFFLE차이만으로 구조고유효과를 확정하지 않는다.

## 과거 실패와 이번 진단의 차이

GLIM3_180은 int8확신계수/XNOR순환상태와 자격흔적을 학습했으나 합성주력 정확도16.3889%로
90%문턱에 실패했고 자연학습은 봉인됐다. GLIM4 recurrent bit lattice는 TRUE7.385026BPC로
기존joint 대비악화하고 close됐다. 두 방식의 폭/게이트/인접 규칙을 수정하거나 재실행하지 않았다.
이번은 명시적 완성출력 통계가 관측후 변하는 경로를 분리한 검사다. 압축된 순환 기억을
학습했다는 뜻도, 수백 실험에 없던 신규 관계 알고리즘이라는 뜻도 아니다.

## 검산·자원·다음 질문

독립 raw Counter/Unicode 역할분해/양수 혼합식으로 초기학습부터 모든사건을 다시 실행했다.
확률 {audit['probabilities_checked']:,}개, warm/final장부 및 credit 일치.
최대확률오차 {audit['max_probability_error']:.3g}, credit오차 {audit['max_credit_error']:.3g},
문서bits오차 {audit['max_document_bits_error']:.3g}.
11,172코드 왕복, 프레임미완성636,804prefix에서출력없음 확인. 미래suffix를 바꿔도
앞선예측이 같은 primary smoke와 독립 순차재생을 통과했다. 보호해시 불변.

주실행 {ws[0]['seconds']:.6f}초 + 감사 {ws[1]['seconds']:.6f}초 = {seconds:.6f}초.
peak working set {peak:,}B/commit {commit:,}B. watchdog각256MiB/누적240초이내.
warm 장부JSON {diag['warm_state_json_bytes']:,}B → final {diag['final_state_json_bytes']:,}B,
codebook과lockJSON {diag['code_and_lock_json_bytes']:,}B. 두대조분기장부 포함 직렬화 크기이며
전체 배포 크기나 파라미터 수가 아니다. decoder색인/동결복사/출력로그/임시공간은 peak에 포함.
총진단 실행시간이지 속도우위 비교는 아니다.

다음 질문은 비트가 흐르며 배울 수 있는가가 아니라, 고정된 두 비트주소를 넘어
**어떤 문맥 관계를 만들고 유지할지까지 관측오차로 배울 수 있는가**다.
그 전에 이 양성은 개발자료의 단일순서 결과임을 유지하고 신뢰도노브 조정으로 확대하지 않는다.

근거: [계약](D:/글림파일들/_glim_stream_learning_20260917/CONTRACT.md),
[결과](D:/글림파일들/_glim_stream_learning_20260917/RESULT.json),
[독립 감사](D:/글림파일들/_glim_stream_learning_20260917/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 온라인 갱신 제한적 양성 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 비트 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

작동확인/개발양성을 주요 채택과 독립 재현 완료로 바꾸지 않는다. 전체평균 달성률 없음.
''',encoding='utf8')
done={'status':'COMPLETE_STREAM_LEARNING_DIAGNOSTIC','scientific_status':'LIMITED_ONLINE_LEARNING_SIGNAL','report':str(report),'report_sha256':sha(report),
      'elapsed_child_seconds':seconds,'stage2_percent':83,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'seconds':seconds,'document_signs':signs,'difference_in_differences':newmargin-oldmargin,'warm_state_bytes':diag['warm_state_json_bytes'],'final_state_bytes':diag['final_state_json_bytes'],'paragraph_overlap':diag['exact_nonblank_paragraph_overlap']},ensure_ascii=False))
