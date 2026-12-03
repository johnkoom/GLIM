import hashlib,json,math
from collections import defaultdict
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
load=lambda n:json.loads((HERE/n).read_text(encoding='utf8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=load('RESULT.json');m=load('MANIFEST.json');a=load('INDEPENDENT_AUDIT.json');lock=load('MODEL_LOCK.json');start=load('START.json')
assert a['status']=='PASS_INDEPENDENT_PREQUENTIAL_REPLAY' and a['warm_state_equal_original']
for group in [start['protected'],m['protected'],m['prior_input_hashes']]:
    for p,h in group.items():assert sha(Path(p))==h
for p,h in start['code'].items():assert sha(HERE/p)==h
assert sha(HERE/'CONTRACT.md')==start['contract']==m['contract_sha256']
assert sha(HERE/'MANIFEST.json')==start['manifest_sha256'] and sha(HERE/'TEST.jsonl')==m['test_sha256']
ws=[load(f'WATCH_0{i}_{n}.json') for i,n in [(1,'prepare'),(2,'run'),(3,'audit')]]
assert all(w['exit_code']==0 and not w['stopped_for'] for w in ws)
seconds=sum(w['seconds'] for w in ws);peak=max(w['peak_working_set_bytes'] for w in ws[1:]);commit=max(w['peak_pagefile_bytes'] for w in ws[1:])
assert seconds<240 and max(peak,commit)<256*1024**2 and ws[0]['peak_pagefile_bytes']<512*1024**2
b=r['bpc'];docs=load('DOCUMENT_SCORES.json');gain={n:{d:v[n]['raw']-v['TRUE_LIVE']['raw'] for d,v in docs.items()} for n in b if n!='TRUE_LIVE'}
signs={n:{'positive':sum(v>1e-9 for v in ds.values()),'negative':sum(v< -1e-9 for v in ds.values()),'zero':sum(abs(v)<=1e-9 for v in ds.values())} for n,ds in gain.items()}
halves=[{'characters':0,'bits':{n:0. for n in b}} for _ in range(2)];ix=0
for row in load('PREDICTIONS.json'):
    if row['y']==0x110000:continue
    part=halves[int(ix>=r['raw_characters']//2)];part['characters']+=1;ix+=1
    for n,p in row['probabilities'].items():part['bits'][n]-=math.log2(p)
for part in halves:part['bpc']={n:x/part['characters'] for n,x in part['bits'].items()}
diag={'document_gains':gain,'document_signs':signs,'halves':halves,
      'base_update_gain':b['BASE_FROZEN']-b['BASE_LIVE'],'true_update_gain':b['TRUE_FROZEN']-b['TRUE_LIVE'],
      'fixed_credit_count_update_gain':b['TRUE_FROZEN']-b['TRUE_FIXED_CREDIT'],
      'frozen_structure_margin':b['BASE_FROZEN']-b['TRUE_FROZEN'],'live_structure_margin':b['BASE_LIVE']-b['TRUE_LIVE'],
      'warm_state_bytes':(HERE/'WARM_STATE.json').stat().st_size,'final_state_bytes':(HERE/'FINAL_STATE.json').stat().st_size,
      'codebook_lock_bytes':(HERE/'MODEL_LOCK.json').stat().st_size}
(HERE/'DIAGNOSIS.json').write_text(json.dumps(diag,ensure_ascii=False,indent=2),encoding='utf8')
scores='\n'.join(f"| {n} | {v:.9f} | {v-b['TRUE_LIVE']:+.9f} |" for n,v in b.items())
halfrows='\n'.join(f"| {j+1} | {v['characters']} | {v['bpc']['BASE_LIVE']:.6f} | {v['bpc']['TRUE_LIVE']:.6f} | {v['bpc']['SHUFFLE_LIVE']:.6f} |" for j,v in enumerate(halves))
report=ROOT/'GLIM_비트프레임_온라인학습_새문서재현_2026-09-17.md'
report.write_text(f'''# 글림 비트 프레임 온라인 학습 — 새 문서 재현

2026-09-17 · **REPLICATED_ONLINE_SIGNAL_NOT_BIT_GATE** · 실행 완료 · 독립 검산 PASS.

## 결과

직전과 동일한 초기 장부·규칙으로 새{len(docs)}문서16,431자를 순차 평가했다.
TRUE_LIVE는 동결TRUE보다 {r['gains_true_live']['TRUE_FROZEN']:.9f} BPC,
BASE_LIVE보다 {r['gains_true_live']['BASE_LIVE']:.9f} BPC,
SHUFFLE_LIVE보다 {r['gains_true_live']['SHUFFLE_LIVE']:.9f} BPC 개선됐다.
이전 개발자료 결과 +0.797733/+0.035028/+0.008178과 방향이 같았다.
온라인 갱신 문턱+.01은 통과. 비트추가 문턱은SHUFFLE대비+.01에다시미달했다.
추가credit갱신은고정credit보다 {r['gains_true_live']['TRUE_FIXED_CREDIT']:+.9f} BPC로
이번에도 양성이 없다. 작은 차이를 강한 악화로 해석하지 않는다.

| 방식 | 원문 BPC | TRUE_LIVE 대비 추가 손실 |
|---|---:|---:|
{scores}

EOS는LIVE계열 {r['eos_bits']['TRUE_LIVE']:.9f}bits, FROZEN계열 {r['eos_bits']['TRUE_FROZEN']:.9f}bits.
원문BPC는EOS를뺀원문글자분모로보고하고EOS별도보존. 비한글/미등록출력은기존정규화확률식에포함했다.

## 재현에서 바꾼 것과 고정한 것

바뀐것은평가문서뿐이다. 기존TRAIN의동일26문서32,355자/32,633사건으로warmup했으며
WARM_STATE의byte해시가원래실험과완전히같다. 이전평가중학습된FINAL_STATE는사용하지않았다.
bit10/bit15,4분기,계수8/16/32/64,관계후보비율.25,코드치환seed,누적우도credit,
6개비교방식과효과문턱은유지했다. 실행코드의자료입출력만새문서로연결했다.

한글58bit프레임완성후예측점수를계산하고해당정답으로관계빈도/credit를갱신한다.
평가글자의정답은그글자채점후이후예측의학습자료가된다. 문단마다문맥만초기화하고장부는유지한다.
따라서사전고정알고리즘의새문서prequential재현이지고정모델held-out검증은아니다.
프레임중간은decoder만갱신한다. bit당학습이나경계없는원시비트예측의결과도아니다.

## 새 입력의 격리

이전연속연구 {m['excluded_documents']}문서/{m['excluded_paragraphs']}개비공백정확문단을제외했다.
새평가 {len(docs)}문서/{m['test_characters']}자/{m['test_paragraphs']}문단/{m['test_events']}사건.
문서및정확문단중복0. 같은뉴스원천의사전고정내용hash조건으로추출했고seed/문서를결과로재선택하지않았다.
이는제외목록기준의새자료이며모든역사적GLIM자료와의미노출보장은아니다.
기존CAL/TEST는중복제외목록읽기에만사용했고점수를다시계산하지않았다.
prepare가추출·hash용원천을읽었고run은MODEL_LOCK작성후새원문을파싱했다.

TEST SHA256: {m['test_sha256']}.
원천member SHA256: {m['member_sha256']}.
warm상태 SHA256: {lock['warm_state_sha256']}.

## 무엇이 재현되었나

신뢰도를동결한채빈도만갱신해도동결모델대비 {diag['fixed_credit_count_update_gain']:.9f} BPC개선.
관계빈도갱신의양성은새문서에서도유지됐다. 추가credit조정의효과는없었다.
BASE도온라인갱신으로 {diag['base_update_gain']:.9f} BPC개선됐다.
GLIM의BASE대비우위는동결 {diag['frozen_structure_margin']:.9f} → 온라인 {diag['live_structure_margin']:.9f} BPC로줄었다.
따라서온라인화가GLIM상대우위를증폭했다거나관계장부의크기증가없이성능이올랐다는결론은틀리다.
동결대조는추가학습량이다르므로동예산효율비교가아니다.

문서별 TRUE_LIVE의BASE대비양수 {signs['BASE_LIVE']['positive']}/음수 {signs['BASE_LIVE']['negative']},
SHUFFLE대비양수 {signs['SHUFFLE_LIVE']['positive']}/음수 {signs['SHUFFLE_LIVE']['negative']}.
장부가앞선문서에서학습되므로이들을서로독립인고정모델시험으로세지않는다.

| 평가 절반 | 글자 | BASE_LIVE | TRUE_LIVE | SHUFFLE_LIVE |
|---|---:|---:|---:|---:|
{halfrows}

전후반내용이다르므로학습기울기우위로해석하지않는다. SHUFFLE은1개고정seed/동일4분기지만
점유수TRUE={r['final_branch_counts']['TRUE']}, SHUFFLE={r['final_branch_counts']['SHUFFLE']}로다르다.
빈도·정보량까지맞춘표현소유권대조와별도큰자료는여전히미측정이다.

다음설계의근거는빈도갱신을살리고,실익이반복확인되지않은신뢰도미세조정을늘리지않는것이다.
어떤비트문맥관계를만들고공유할지자체를학습하는후보는별도정의해야한다.
고정분기내학습의양성을그후보가이미구현되었다는주장으로바꾸지않는다.

## 검산과 자원

독립Counter/Unicode역할분해/양수혼합식으로모든관측전확률 {a['probabilities_checked']:,}개,
warm/final장부와credit를검산했다. 확률오차 {a['max_probability_error']:.3g},
credit오차 {a['max_credit_error']:.3g}, 문서bits오차 {a['max_document_bits_error']:.3g}.
입력중복0,새문서내용hash/선택bucket/원본warmhash/보호파일/계약·실행코드hash불변확인.
11,172코드/636,804미완성prefix 및미래suffix변경앞선예측불변검사도통과했다.

준비 {ws[0]['seconds']:.6f}초/실행 {ws[1]['seconds']:.6f}초/감사 {ws[2]['seconds']:.6f}초,
child합 {seconds:.6f}초. 준비peakcommit {ws[0]['peak_pagefile_bytes']:,}B(512MiB내),
실행·감사peakworking {peak:,}B/commit {commit:,}B(256MiB내), 누적240초내.
장부JSON {diag['warm_state_bytes']:,}→{diag['final_state_bytes']:,}B,codebook·lock {diag['codebook_lock_bytes']:,}B.
두대조분기포함직렬화크기이며총배포비용/속도/압축이점은아니다. GPU/외부모델/재튜닝없음.

근거: [계약](D:/글림파일들/_glim_stream_replication_20260917/CONTRACT.md),
[결과](D:/글림파일들/_glim_stream_replication_20260917/RESULT.json),
[독립 감사](D:/글림파일들/_glim_stream_replication_20260917/INDEPENDENT_AUDIT.json).

## 순차 단계

| 단계 | 목표 | 달성률 | 상태 |
|---|---|---:|---|
| ① | 비트 표현·합법 입출력 | 100% · 4/4 | 현재 범위 완료 |
| ② 📍 | 관계 학습·문맥별 선택 | 83% · 5/6 | 온라인 양성 재현, 비트추가 문턱 미달 |
| ③ | 통합 관계 알고리즘 | 0% | 대기 |
| ④ | 비트 구조·연산 이점 | 0% | 대기 |
| ⑤ | 일반 예측기·확장성 | 0% | 대기 |
| ⑥ | Transformer 초과 | 0% | 대기 |

전체달성률평균없음. 이번재현은이미충족한②재현항목을재가산하거나주요채택문턱을대신하지않는다.
''',encoding='utf8')
done={'status':'COMPLETE_STREAM_NEW_DOCUMENT_REPLICATION','scientific_status':'REPLICATED_ONLINE_SIGNAL_NOT_BIT_GATE','report':str(report),
      'report_sha256':sha(report),'elapsed_child_seconds':seconds,'stage2_percent':83,'artifacts':{p.name:sha(p) for p in HERE.iterdir() if p.is_file() and p.name!='COMPLETION.json'}}
(HERE/'COMPLETION.json').write_text(json.dumps(done,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'documents':len(docs),'seconds':seconds,'signs':signs,'warm_bytes':diag['warm_state_bytes'],'final_bytes':diag['final_state_bytes']},ensure_ascii=False))
