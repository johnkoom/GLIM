"""Read completed artifacts and write interpretation/closure; no fitting or scoring."""
import hashlib,json
from pathlib import Path
from collections import defaultdict
from datetime import datetime,timezone
H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists();p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
for e in load(H/'LOCK.json')['files']:assert sha(e['path'])==e['sha256']
for n,s in load(H/'MODEL_FREEZE.json')['files'].items():assert sha(H/n)==s
r=load(H/'RESULT.json');a=load(H/'AUDIT.json');pred=load(H/'PREDICTIONS.json')
watch=[load(H/('WATCH_'+phase+'.json')) for phase in ('run','audit')]
assert all(w['exit_code']==0 and w['stopped_for'] is None for w in watch)
assert sum(w['seconds'] for w in watch)<=60
assert a['verdict']=='PASS_INDEPENDENT_SYNTHETIC_REPLAY'
assert r['verdict']=='NO_GAIN_IN_SYNTHETIC_TRANSITION_SCOPE'
groups=defaultdict(list)
for m,x in zip(pred['TRUE']['meta'],pred['TRUE']['loss']):
    groups['source' if m[1]==0 else 'EOS' if m[2]==1114112 else 'end' if m[2] in (46972,47560) else 'repeat'].append(x)
category={k:{'symbols':len(v),'mean_loss':[sum(x[i] for x in v)/len(v) for i in range(5)]} for k,v in groups.items()}
capacities={}
for rep in ('TRUE','JAMO'):
    M=load(H/(rep+'_MODEL.json'));L=load(H/(rep+'_LOOKUP.json'));G=load(H/(rep+'_GRAMMAR.json'))
    capacities[rep]={'transition_states':len(M['g']),'transition_count_slots':2*len(M['g']),
      'lookup_count_groups':L['groups'],'lookup_count_slots':2*len(L['counts']),
      'grammar_classes':len(G),'rollback_value_checks':M['rollback_value_checks'],
      'rollback_verified_attempts':M['rollback_verified_attempts'],
      'actual_graph_and_grammar_fallback_files_bytes':sum((H/(rep+'_'+name+'.json')).stat().st_size for name in ('MODEL','GRAMMAR','FALLBACK'))}
baseline=load(H/'BASELINE.json')
capacities['baseline']={'unigram_observed_keys':len(baseline['unigram']),
 'bigram_contexts':len(baseline['bigram']),'bigram_observed_pairs':sum(len(v) for v in baseline['bigram'].values())}
diagnostic={'scope':'posthoc descriptive decomposition of saved predictions; no new fit or scoring',
 'category_losses':category,'actual_capacities':capacities,'test_distinct_strings':8,'copies_each':64,
 'mean_symbols_per_trace':r['scores']['TRUE']['symbols']/r['test_traces'],
 'one_bit_relation_only_bpc':r['test_traces']/r['scores']['TRUE']['symbols'],
 'total_empirical_gain_not_bounded_by_relation_only_quantity':True}
save('DIAGNOSTIC.json',diagnostic)
decision={'registered_verdict':r['verdict'],'secondary_interpretation':'LIMITED_SYNTHETIC_TRANSITION_SIGNAL',
 'audit':a['verdict'],'execution_state':'ONE_AUTHORIZED_COMPONENT_COMPLETED_NO_RETRY',
 'gate_changed':False,'mechanism_impossible_claim':False,'whole_goal_achieved':False,
 'stage2':'83% (5/6)','natural_or_gpu_followup_authorized':False,
 'next_design_question':'Separate relation-specific information recovery from whole-symbol utility, and match support/capacity before natural transfer testing',
 'stop_current_knob_repairs':True,'goal_document_sha256':sha(ROOT/'GLIM_DEFAULT_GOAL.md'),
 'old_seals_preserved_except_single_authorized_component':True}
save('DECISION_RESULT.json',decision)
redteam='''# 연속 레드팀 최종 읽기 검토

등록 실패 판정은 맞다. 관계 학습 전체가 안 됐다고 해석하면 틀리다.

미관측45·47·51·59길이의 전이 모델 missing edge0, 끝 글자 bigram 대비 약0.996bit 개선, 전체0.016340804BPC 개선이다. 반복 글자 소폭 악화와0.02BPC 문턱 미달을 함께 보고한다. 독립 감사 손실 오차0이다.

서로 다른8개 문자열을 각각64번 복제했다.512개의 독립 일반화 사례가 아니다. 평균53.5기호에서 관계 정보1bit의 회복은0.018691589BPC다. 전체 경험적 이득0.02가 수학적으로 불가능하다고 확대하지 않는다.

등록 실패 유지와 제한된 합성 작동 신호의 별도 기록이 적절하다. 문턱 변경·재실행·달성률 상승은 없다. 자연어·native 독점 효과·속도 증거가 아니다. 읽기만 했으며 수정·학습·새 채점은 하지 않았다.
'''
(H/'REDTEAM_RESULT.md').write_text(redteam,encoding='utf-8')
table='\n'.join('|'+rep+'|'+''.join(f'{x:.9f}|' for x in r['scores'][rep]['bpc']) for rep in ('TRUE','JAMO'))
lengths='\n'.join(f"|{k}|{v['symbols']}|{v['bpc'][0]:.9f}|{v['bpc'][4]:.9f}|{v['bpc'][4]-v['bpc'][0]:.9f}|" for k,v in r['length_results']['TRUE'].items())
cat='\n'.join(f"|{k}|{v['symbols']}|{v['mean_loss'][0]:.9f}|{v['mean_loss'][4]:.9f}|{v['mean_loss'][4]-v['mean_loss'][0]:.9f}|" for k,v in category.items())
seconds=sum(w['seconds'] for w in watch);peak=max(w['peak_working_set_bytes'] for w in watch)
report=f'''# 공유 전이 학습 한 판: 합성 결과

**등록 관문은 미달했다. 전이 학습이 작동하는 제한된 양성은 확인했다.** `NO_GAIN_IN_SYNTHETIC_TRANSITION_SCOPE`를 유지하고 `LIMITED_SYNTHETIC_TRANSITION_SIGNAL`을 별도 해석으로 기록한다. 이 판정은 현재 자료·구현·문턱의 판정이며 관계 학습의 불가능성 판정이 아니다.

사용자가 '이 한 판만 허용'으로 작은 ALERGIA 부품 검사를 승인했다. 자연어·GPU·외부 pretrained·다른 봉인을 포함하지 않는다. 사전 코드·계약과 모델 동결 hash를 보존했다. 재실행은0이다. 과거 제안 DECISION의 승인 대기 상태는 당시 기록이며 최종 상태는 DECISION_RESULT다.

## 질문과 글림의 역할

정확 prefix를 다시 조회하는 상태표를 넘어, 관측 비트를 읽을 때 공유 상태의 다음 전이까지 배우면 처음 보는 길이에도 관계를 호출할 수 있는지 검사했다. 글림은 초중종성의 가역58비트와 합법 잔여 언어를 제공한다. 모델은 비트로 정수 상태를 갱신하고 그 상태에서 다음 합법 비트의 count를 읽는다. 임베딩은 없다.

ALERGIA식 분포·재귀 후속 합동은 기존 범용 학습 부품이다. 최초 발명으로 주장하지 않는다. 관련 원리의 positive trace 학습은 [FlexFringe 2025](https://lmcs.episciences.org/16573/pdf)에 있다. 이 toy의 성공은 글림만의 구조 우위나 자연어 의미 학습을 입증하지 않는다.

## 자료와 결과

학습2048trace는 `가 다^k 라 EOS`와 `나 다^k 마 EOS` 각1024개다. k는seed20261008143의 geometric(.25), 최대44다. 모델을 전부 동결한 뒤45·47·51·59길이를 검사했다. source·길이별64복제, 합512trace·27392기호이며 EOS를 포함한다. **서로 다른 문자열은8개다.512개의 독립 사례로 세지 않는다.**

BPC는 낮을수록 좋다. 실제 출력은11172한글과EOS의 합법 조건부 확률이며 검사집합은 작은 합성 범위다.

|표현|전이 학습|정확 prefix LOOKUP|글자마다 RESET|UNIGRAM|BIGRAM|
|---|---:|---:|---:|---:|---:|
{table}

native 전이는 LOOKUP보다1.053983963BPC, BIGRAM보다0.016340804BPC 좋았다. 등록 기준은 LOOKUP·RESET·BIGRAM 각각보다0.02BPC 개선이다. BIGRAM 기준을 못 넘겨 PASS가 아니다. JAMO도0.016176192BPC 개선으로 같은 관문에 미달했다. RESET은 시작 분포까지 바꾸므로 큰 이득을 순수 장거리 기억 효과로 해석하지 않는다.

|반복 길이k|기호 수|native 전이|BIGRAM|이득 BPC|
|---|---:|---:|---:|---:|
{lengths}

학습 prefix node는native6917, JAMO1805였다. 학습 뒤 상태는304와83이다. LOOKUP count group은3475와849다. 같은 정보를 사용해도 실제 용량은 다르다. native와JAMO 차이는0.000164612BPC이며 글림 고유성의 증거로 사용하지 않는다. 전이의 검사 missing edge는 양쪽0, native LOOKUP452608·RESET1451776bit query는 fallback으로 갔다.

## 무엇이 됐고 왜 문턱을 못 넘겼나

저장된 손실을 위치별로 분해한 사후 진단이다. 문턱이나 후보를 다시 선택하지 않았다.

|위치|기호 수|native 전이 손실|BIGRAM 손실|기호당 이득bit|
|---|---:|---:|---:|---:|
{cat}

끝 글자의 이득은0.995983556bit다. 긴 반복 뒤 끝 글자 예측을 개선한 신호가 있다. 반면 반복 글자에서는0.002293694bit씩 악화되고 반복 위치가 대부분이라 전체 이득을 줄인다. 관측된 분해 이상의 학습 실패 원인을 확정하지 않는다. 낮은 지원의 후속 병합은 통계 동등성 증명이 아니다.

평균53.5기호/trace에서 이 장치의 source가 알려주는 이진 끝 글자 정보는 문장당1bit다. **그 정보만 완벽히 회복한 이득은1/53.5=0.018691589BPC**로 등록0.02보다 낮다. 순수 관계 회복을 보려는 문턱이 전체 기호 분모에 비해 높았다는 평가 설계 한계다. 경험적 BIGRAM의 다른 적합 손실까지 개선하면 전체 이득은 달라질 수 있으므로 '0.02가 수학적으로 불가능했다'고 말하지 않는다. 결과를 본 뒤 문턱을 낮추거나 PASS로 바꾸지 않는다.

## 검산과 비용

독립 감사는 생산 코드 import·재학습 없이 Unicode에서 bit frame과 합법 prior를 다시 계산했다. 양쪽27392기호의 손실 오차는0이다. count17444개, graph387상태, membership·후속 합동·최종 edge 보존을 검사했다. 거절 병합698건의 첫 변경 전 값과 rollback 뒤 값은 생산 assert로 검사했다. suffix를 바꾼 공통 prefix의 손실54개는 독립 재생에서도 불변이다. 합법 출력 질량은 local conditional normalization으로 검산했고 모든 state×11173기호를 전수 합산하지 않았다.

WATCH run은{watch[0]['seconds']:.7f}초, 감사는{watch[1]['seconds']:.7f}초, 합{seconds:.7f}초다. child process 최대 working set은{peak}B, 약{peak/1024**2:.2f}MiB다. watchdog 부모의 메모리는 직접 합산 계측하지 않았다. 각 child의 working set·private·pagefile 한도 감시는 통과했다. 전체 학습쌍 검사25879회, 두 표현 prefix node8722개로 등록 한도 안이다. 폴더64MiB도 종료 시 검증한다.

이 비용은 한 판의 생성·학습·저장·재로딩·채점과 별도 검산이다. 문서 검토·보고서 작성 walltime, 전력, 반복 timing은 측정하지 않았다. matched 실행 비용 비교나 Transformer 속도 우위로 사용하지 않는다.

## 순차 단계와 다음 판단

|순서|단계|달성률|상태|
|---|---|---:|---|
|①|비트 표현·합법 구조|100% (4/4)|완료|
|②|관계 학습·선택|83% (5/6)|현재|
|③|통합 관계 알고리즘|0%|대기|
|④|구조·연산 이점|0%|대기|
|⑤|일반 예측·확장성|0%|대기|
|⑥|Transformer 초과|0%|대기|

83%는 체크리스트 비율이며 성능이나 성공 확률이 아니다. 합성 부품 신호로②를 완료하지 않는다. 넓은 연구 GOAL은 active다.

**맞음:** 학습한 비트 전이가 미관측 길이에서도 작동했고 끝 글자 손실을 개선했다. **틀림:** 등록 관문 통과, 전이 학습 전체 실패, 글림 전용 우위라는 해석. **미확인:** 같은 지원·출력용량에서의 전이 공유 효과, 자연 문맥으로의 이전, 전체 LM 품질·총비용 우위다.

다음 설계에는 관계 위치의 정보 회복과 전체 원문 실용 이득을 구분하고, 정확 prefix 조회 없는 공유 전이를 같은 지원·용량의 대조와 비교하는 질문을 남긴다. 이번 코드의alpha·지원·seed·문턱 수리는 하지 않는다. 자연어 계약·새 실행의 권한은 이번 승인이 아니다.

원시 근거는 `_glim_transition_sharing_proposal_20261008`의 LOCK, MODEL_FREEZE, RESULT, AUDIT, DIAGNOSTIC, WATCH, DECISION_RESULT, REDTEAM_RESULT, CLOSURE다.
'''
path=ROOT/'GLIM_공유전이학습_합성검사_결과_2026-10-08.md';assert not path.exists();path.write_text(report,encoding='utf-8')
files=[p for p in H.iterdir() if p.is_file()]+[path]
assert sum(p.stat().st_size for p in H.iterdir() if p.is_file())<64*1024**2
save('CLOSURE.json',{'utc':datetime.now(timezone.utc).isoformat(),'scientific_verdict':r['verdict'],
 'execution_complete':True,'watch_seconds':seconds,'goal_active':True,'followup_authorized':False,
 'files':[{'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size} for p in sorted(files)]})
print(json.dumps({'report':str(path),'files':len(files),'watch_seconds':seconds,'diagnostic':diagnostic},ensure_ascii=False))
