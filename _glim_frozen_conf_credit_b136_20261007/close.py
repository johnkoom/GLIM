"""Close the measured fixed diagnostic; never fit or score a new candidate."""
import hashlib,json,math
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parent
load=lambda p:json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(name,value):
    p=H/name;assert not p.exists(),p
    p.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def write(path,text):
    p=Path(path);assert not p.exists(),p;p.write_text(text,encoding='utf-8')
def verify(manifest):
    for x in load(manifest)['files']:assert sha(x['path'])==x['sha256'],x['path']
verify(H/'LOCK.json')
result=load(H/'RESULT.json');audit=load(H/'AUDIT.json');summary=load(H/'SUMMARY.json')
assert result['status']=='PRODUCTION_DECOMPOSITION_AUDIT_PENDING' and audit['status']=='PASS'
groups=load(H/'GROUPS.json');leaves=load(H/'LEAVES.json');j=groups['JOINT_REL_TRUE']['partitions']
watches=[load(p) for p in sorted(H.glob('WATCH_*.json')) if not p.stem.endswith('_START')]
assert len(watches)==2 and all(x['exit_code']==0 and x['stopped_for'] is None for x in watches)
main=next(x for x in watches if x['script']=='run.py');check=next(x for x in watches if x['script']=='audit.py')
total=math.fsum(x['seconds'] for x in watches);assert total<60
peak=max(x[k] for x in watches for k in ('peak_working_set_bytes','max_sampled_private_bytes','peak_pagefile_bytes'))
assert peak<=268435456
prior=load(ROOT/'_glim_joint_role_stage_b135_20261007'/'COST.json')
cost={'schema':'glim.b136.cost.v1','main_seconds':main['seconds'],'audit_seconds':check['seconds'],
    'total_child_seconds':total,'total_child_limit_seconds':60,'peak_measured_bytes':peak,'memory_limit_bytes':268435456,
    'artifact_limit_bytes':67108864,'artifact_bytes_before_last_watch_finish':check['artifact_bytes_before_watch_finish'],
    'main_attempts':1,'audit_attempts':1,'child_failures':0,'cap_stops':0,'cap_retries':0,'ordinary_repairs_after_lock':0,
    'production_fixed_PROP_count_reconstructions':6,'audit_fixed_PROP_count_reconstructions':6,
    'production_new_parent_fits':0,'independent_PROP_parent_reconstructions':1,'new_natural_condition_fits':0,
    'new_field_selections':0,'new_adoptions':0,'raw_symbols':20694,'B_scored':False,
    'B119_through_B136_measured_child_seconds':prior['B119_through_B135_measured_child_seconds']+total,
    'preparation_reporting_redteam_walltime_measured':False,'whole_LM_or_energy_cost_measured':False}
save('COST.json',cost)
small=lambda rows:[{k:v[k] for k in ('key','rows','gain_BASE','positive_rows','negative_rows','neutral_rows','zero_prefix_rows')} for v in rows]
analysis={'schema':'glim.b136.analysis.v1','joint_BASE_gain':summary['joint_BASE_gain'],
    'joint_ROOT_raw_gain':summary['joint_ROOT_raw_gain'],'leaf_signed_gains':small(j['leaf']),
    'document_signed_gains':small(j['doc']),'output_prefix_signed_gains':small(j['field_prefix']),
    'output_value_signed_gains':small(j['field_value']),'PROP_actual_prefix_support_bins':small(j['field_support']),
    'positive_rows':sum(x['positive_rows'] for x in j['leaf']),'negative_rows':sum(x['negative_rows'] for x in j['leaf']),
    'neutral_rows':sum(x['neutral_rows'] for x in j['leaf']),
    'raw_positive_bits':summary['raw_positive_bits'],'raw_negative_bits':summary['raw_negative_bits'],
    'rare_input_su_leaf_gain':summary['rare_su_leaf_gain'],'output_glyph_su_gain':next(x['gain_BASE'] for x in j['glyph'] if x['key']==[ord('수')-0xac00]),
    'selected_relation_conditions':0,'input_conditions_use_last_completed_word_only':True,
    'not_new_causal_or_generalization_evidence':True,'deleting_any_group_not_evaluated':True,
    'support_based_filter_not_evaluated':True,'all_legal_outputs_not_enumerated_in_B136':True}
save('ANALYSIS.json',analysis)
redteam='''# B136 실행 후 연속 레드팀 점검

같은 승인된 읽기 전용 에이전트 /root/glim_stage2_redteam_replacement를 재사용했다. 새 에이전트·파일 수정·추가 실행0이다.

확정 계산 오류는 발견되지 않았다. LOCK765파일이 일치했고 run/audit 각1회,합계11.6503705초다. 한도 중단·오류·재시도0이다.

V세 잎 합 +11.964544비트와 희귀 입력 수/C잎 +0.805565비트가 전체 +12.770109비트다. V잎 각각은 +7.213245,−2.581119,+7.332417비트이므로 모두 개선됐다는 해석은 틀리다. CONF69/80번 문서는 음수다. 양의 행합 +207.483546과 음의 행합−194.713437이 크게 상쇄된다. 수/C잎12사건의 양성은 원래 지원 문턱을 충족하지 않는다.

감사는 원문20694기호,CONF1999행×6모델의 관측 정답 확률11994개,증거항119940개,54개 분할을 검산했다. 모든 합법 출력 전수 정규화나 새 독립 평가를 검사했다는 뜻은 아니다. 원래 PROP 잎 지원도 직접 대조했다.

구조분포 +160.700351비트와 Q +12.770109비트의 차이는 고정 혼합식의 기술통계다. 이를 R의 인과적 방해량으로 부르면 과장이다. 출력값·prefix 지원 구간의 사후 층화는 지원 필터나 잎 삭제의 성능을 증명하지 않는다.

원본 RESULT의 AUDIT_PENDING과 별도 AUDIT PASS는 모순이 아니다. B135 거절·배포 NO_GAIN,단계②83%는 유지한다.
'''
write(H/'REDTEAM_POSTRUN.md',redteam)
report=ROOT/'GLIM_동결확인이득_B136_입력잎과출력부분_분해_2026-10-07.md'
decision={'schema':'glim.b136.decision.v1','unit_execution_status':'COMPLETE',
    'scientific_verdict':'PASS_FROZEN_CONF_DECOMPOSITION','audit_status':'PASS',
    'B135_adoption_verdict_preserved':'NO_GAIN_IN_JOINT_ROLE_STAGE_SCOPE',
    'signal_scope':'LIMITED_RAW_CONFIRMATION_OUTPUT_STAGE_SIGNAL_NOT_ADOPTED',
    'previous_research_goal_turn_classification':'progress','current_goal_turn_classification':'progress',
    'configuration_interlude_counted_as_research':False,
    'changed_authoritative_evidence':'Raw CONF gain comes mostly from V leaves; signed input/output/document conflicts are located without readoption.',
    'continuous_redteam_reused':True,'redteam_preexecution_review':'COMPLETE_READ_ONLY','redteam_postrun_review':'COMPLETE_READ_ONLY',
    'new_redteam_agents':0,'new_learning_or_candidate_search':False,'B_scored':False,
    'native_exclusive_quality_proven':False,'whole_LM_cost_advantage_measured':False,'transformer_comparison_executed':False,
    'next_design_status':'REQUIREMENTS_ONLY_CONTEXT_OUTPUT_SHARING_WITH_CLOSEST_LINEAGE_REVIEW',
    'next_natural_contract_created':False,'next_natural_execution_started':False,
    'whole_goal_status':'active','stage2_percent':83,'stage2_checklist':'5/6','stage3_through_6':'0 waiting',
    'ultimate_goal_percent':0,'report':str(report)}
save('DECISION.json',decision)
f=lambda v:f'{v:+.9f}'
text='''# B136 동결 CONF 이득 분해 · 2026-10-07

맞음: B135의 원시 확인 이득 +12.770109157비트를 고정 입력 잎·출력 부분·문서로 분해했고 독립 감사가 통과했다. 중성 V세 잎의 순합은 +11.964543789비트,희귀 입력 수/C잎은 +0.805565368비트다. 이 진단은 B135의 채택 거절과 실제 배포 NO_GAIN을 바꾸지 않는다.

LM에서 글림의 역할은 어절 조건의 가역 비트 주소를 읽고,같은 조건의 후속 C/V/T 빈도를 기록·조회해 합법 확률을 만드는 것이다. 이번은 어느 공유 단위가 개선과 손실을 함께 만들었는지 찾는 단계②의 원인 진단이다. 의미 연결이나 통합 알고리즘 완성이 아니다.

가까운 선행은 B135 역할/출력 선택,B134 ROOT,B114/CFOR 조건부 출력,B129 손실 위치와 B130 평균/자료량 교차 진단이다. 이번 차이는 거절된 고정 역할 트리의 CONF 행들을 분해하는 것이다. 트리·field·지원·벌점·seed·채택을 수정하거나 새 조건을 찾지 않았다.

입력은 B71 A13의 PROP6 10668기호와 CONF7 10026기호,총20694기호다. 적격 PROP2040/CONF1999행이다. B13 상태·채점,보호 평가·B116 재사용·새 corpus·GPU·외부 model·teacher·유료0이다. 각 경로는 고정 PROP count6개를 재구성했다. 독립 감사는 CONF prior 대조용 PROP 부모1개도 원문에서 재구성했다.

| 고정 예측 | CONF의 BASE 대비 이득(bit) | 원시 ROOT_SELECT 대비(bit) |
|---|---:|---:|
'''
for name in groups:text+=f'| {name} | {f(groups[name]["gain_BASE"])} | {f(groups[name]["gain_ROOT_raw"])} |\n'
text+='''
BASE는 B134 어절 시작 공통 C/pooled V/T다. ROOT_SELECT_RAW 자체가 BASE보다−31.889728689비트 악화한다. 따라서 JOINT의 ROOT 대비 +44.659837846비트에는 ROOT 악화분이 포함된다. TRUE/JAMO와 REL/ABS의 관측 확률은 같다. 네이티브 고유 품질이나 동일 물리 비용을 증명하지 않는다.

| 입력 잎: 마지막 완성 어절의 조건 | 출력 | PROP 지원 | CONF 지원 | BASE 대비(bit) |
|---|---|---:|---:|---:|
'''
labels=['끝 종성=0 거짓,어절 전체 한글 거짓','끝 종성=0 거짓,어절 전체 한글 참','끝 종성=0 참,어절≠수','끝 종성=0 참,어절=수']
for i,(leaf,entry) in enumerate(zip(leaves['JOINT_REL_TRUE'],j['leaf'])):
    text+=f'| {labels[i]} | {"C" if leaf["field"]==1 else "V"} | {leaf["PROP_support"]} | {leaf["CONF_support"]} | {f(entry["gain_BASE"])} |\n'
text+='''
세 V잎 모두 개선된 것은 아니다. 한글 어절이며 끝 종성이0이 아닌 잎은−2.581118698비트다. 세 V잎 합은 희귀 수/C잎 밖의 산술 합이며,그 잎을 삭제한 모델의 평가가 아니다. 선택 RELATION 조건은0개이며 앞 어절은 사용하지 않는다.

| CONF 문서 | 적격 행 | BASE 대비(bit) |
|---|---:|---:|
'''
for x in j['doc']:text+=f'| {x["key"][0]} | {x["rows"]} | {f(x["gain_BASE"])} |\n'
text+='''
5/7문서가 양수이고69번·80번은 음수다. 양의 행은1056개,+207.483546223비트다. 음의 행은937개,−194.713437066비트다. 수치 중립은6개다. 중립 구간1e−12는 집계용이며 채택 문턱이 아니다.

출력 초성을 prefix로 하는 V분해에서는 ㅇ +31.349679304,ㅅ +10.903015282,ㄴ +10.732781938비트이고,ㅎ −22.901370608,ㅁ −12.688585909,ㅂ −5.038121946비트다. 이들은 같은 V수정의 출력별 이득과 손실이 상충한다는 관측이다. 원래 모델도 V|C를 사용한다. 따라서 새 조건부 출력의 발견이나 특정 초성 삭제 효과로 해석하지 않는다.

출력 중성 분해에서는 ㅏ +31.589373879,ㅐ +12.200764206비트와 ㅢ −22.161839669,ㅣ −19.324229643비트가 함께 있다. 출력 글자 수는+11.762147772비트이나 입력 어절 수/C잎의+0.805565368비트와 다른 분할이다. 입력 조건과 출력 글자를 혼동하지 않는다.

| V의 실제 PROP prefix 지원 N | CONF 행 | BASE 대비(bit) |
|---|---:|---:|
'''
bins={0:'0',1:'1~15',2:'16~63',3:'64~255',4:'256이상'}
for x in j['field_support']:
    if x['key'][0]==2:text+=f'| {bins[x["key"][1]]} | {x["rows"]} | {f(x["gain_BASE"])} |\n'
text+='''
N은 CONF 관측수가 아니라 PROP의 실제 C/CV 조건부 분모다. 작은 지원 구간이 음수이고64~255구간이 양수라는 것은 사후 기술통계다. 지원이 실패 원인이라는 인과 결론이나 이 구간을 골라 읽는 모델의 성공 증거는 아니다. 전체·prefix count0은 BASE 복귀를 실제 독립 read로 확인했다.

정확 혼합식은 Q0=(R+S)/2,S=R_H·p0C·p0V·p0T,t=pF/p0F,w=S/(R+S)이며 행별 이득은 log2(1+w(t−1))이다. 고정 구조분포의 log2(t) 합은+160.700351025비트,실제 Q의 합은+12.770109157비트다. S에도 R prior가 있으므로 두 값의 차이는 R을 제거한 효과가 아니다.

독립 감사는 신규 core/run을 import하지 않고 Unicode/Counter로 원문20694기호,encoder11172코드,PROP 부모1개·context14517개,고정 count6개를 재구성했다. CONF1999행×6모델의 관측 정답 확률11994개,증거항119940개,별도 분할54개·2776행을 확인했다. 확률 최대 log2오차6.406853007629837e−16,증거항 최대오차6.800116025829084e−16,혼합식 최대오차8.881784197001252e−16이다. 원래 B135의 총합·문서합·PROP/CONF 잎 지원과 일치한다.

9개 분할표는 각각 전체 이득의 별도 분해다. 서로 더하면 중복된다. 이번 감사는 모든 합법 출력의 전수 정규화나 새 독립 최종 평가가 아니다. 목표를 보지 않는 조건 경로는 원문 pre-target 상태와 word-only 라우팅으로 확인했다. 새로운 모든 정답에 대한 counterfactual 전수검사를 했다고 주장하지 않는다. 원본 RESULT는 감사 대기 상태로 보존하고 AUDIT/DECISION에서 독립 PASS를 기록했다.

'''
text+=f'비용은 main {main["seconds"]:.12f}초 + audit {check["seconds"]:.12f}초 = {total:.12f}초/60초다. 최대 계측 메모리 {peak}바이트/268435456바이트,산출물 상한64MiB,실패·한도 중단·재시도0이다. B119~B136 누적 child는 {cost["B119_through_B136_measured_child_seconds"]:.12f}초다. 준비·보고·레드팀 벽시계,전력,단일 배포 전체 LM 비용은 미측정이다.\n\n'
text+='''다음 설계 질문은 입력 어절 조건과 출력 부분주소를 함께 공유 단위로 학습하면서 기존 강한 BASE를 유지할 수 있는가다. 현재 분포도 이미 V|C를 쓰므로 단순한 출력 prefix 추가는 새 가설이 아니다. B115의 prefix 신뢰 선택,B114/CFOR의 조건부 출력,B132의 부분출력 공유와 비교해 어떤 실패 메커니즘을 바꾸는지 먼저 명시해야 한다. CONF에서 본 ㅇ/ㅎ나 높은 지원 구간을 사후 규칙으로 고르지 않는다. 독립 검증에는 이후 노출되지 않은 자료가 필요하다. 현재 후속 가설·자연 계약·실행0이며 자동 후속 실행 예약0이다.

| 순차 단계 | 현재 위치 | 체크리스트 달성률 |
|---|---|---:|
| ① 비트 표현·합법 구조 | 완료 | 100%(4/4) |
| ② 관계 학습·선택 | 현재 | 83%(5/6) |
| ③ 통합 관계 알고리즘 | 대기 | 0% |
| ④ 구조·연산 이점 | 대기 | 0% |
| ⑤ 일반 예측·확장성 | 대기 | 0% |
| ⑥ Transformer 초과 | 대기 | 0% |

달성률은 단계 체크리스트이며 성능 향상률이나 성공 확률이 아니다. 최종 목표0%,GOAL 활성이다. 이전 연구 GOAL 턴은 B135 실행·독립 감사·폐쇄의 progress였다. 작성 설정 확인은 연구 진전으로 세지 않는다. 이번 GOAL 턴은 실행 증거와 손실 위치를 추가한 progress다.

원시 근거: _glim_frozen_conf_credit_b136_20261007의 CONTRACT/LOCK/RESULT/AUDIT/EVIDENCE/GROUPS/LEAVES/SUMMARY/ANALYSIS/COST/DECISION/REDTEAM_PREEXEC/REDTEAM_POSTRUN/WATCH/CLOSURE. B135 원본은 그대로 보존했다.
'''
assert not any('\u3400'<=ch<='\u9fff' or '\u3040'<=ch<='\u30ff' or ch=='\u3002' for ch in text+redteam)
write(report,text)
road=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
backup=ROOT/'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.before-b136-20261007.bak'
assert not backup.exists();old=road.read_bytes();assert old.decode('utf-8-sig').startswith('# B135 최신 상태')
backup.write_bytes(old)
head=f'''# B136 최신 상태 · 2026-10-07

B135 동결 CONF 이득을 입력 잎·출력·문서로 분해하고 독립 감사했다. 전체+12.770109157비트 중 V세 잎 순합+11.964543789,희귀 입력 수/C잎+0.805565368비트다. V잎 하나는−2.581118698비트,CONF69/80문서는 음수다. 양의 행합+207.483546223과 음의 행합−194.713437066이 상쇄된다. PASS_FROZEN_CONF_DECOMPOSITION은 진단 검산이며 B135 채택 거절과 배포 NO_GAIN은 유지한다.

V|C의 출력 prefix에서 ㅇ+31.349679304/ㅎ−22.901370608비트 상충을 확인했다. 원래 모델도V|C이며 지원 구간·출력값은 사후 분해다. 그룹 삭제·지원 필터·R 제거 효과는 평가하지 않았다. 원문20694기호,확률11994개·증거항119940개·54분할 독립 감사 PASS,child{total:.9f}초/60초,오류·한도 중단·재시도0이다. 같은 레드팀 사전·사후 검토 완료.

다음은 입력 조건과 출력 부분주소의 공유 단위를 B115/B114·CFOR/B132와 비교해 실제 실패 메커니즘의 변경을 정의하는 설계 질문이다. CONF 그룹을 사후 후보로 채택하지 않는다. 새 자연 계약·후속 실행0. ①100%(4/4),②83%(5/6),③~⑥0%대기,최종0%,GOAL 활성.

근거: {report.name}

'''
road.write_text(head+old.decode('utf-8-sig'),encoding='utf-8')
note=Path(r'C:\Users\kenlu\.codex\memories\extensions\ad_hoc\notes\2026-10-07-glim-b136-frozen-conf-output-conflict.md')
write(note,f'''# GLIM B136 동결 확인 이득 분해

2026-10-07. 사용자의 중요 연구 사항 자동 저장 지시에 따라 기록했다. cwd D:\\글림파일들. 최신 판정·폐쇄를 실제 확인해서 사용한다.

B136 PASS_FROZEN_CONF_DECOMPOSITION: B135 원시 CONF+12.770109157비트 중 V세 잎 합+11.964543789,희귀 입력 수/C잎+0.805565368이다. V잎 하나는−2.581118698이며69/80문서는 음수다. 양의 행합+207.483546223과 음의 행합−194.713437066이 상쇄된다. 출력 초성별 V분해는ㅇ+31.349679304/ㅎ−22.901370608이다.

원래 모델도V|C이고 RELATION 선택0이다. 지원 구간과 출력값은 사후 분해이며 새 필터·삭제·R 제거·일반화 효과가 아니다. 출력 글자 수+11.762147772와 입력 어절 수/C잎+0.805565368을 구분한다. TRUE/JAMO 동치는 native 고유 비용 증거가 아니다.

감사: 원문20694기호,CONF1999×6확률11994개,증거항119940개,54분할; 관측 정답 확률 검산이며 모든 합법 출력 전수검사는 아니다. child{total:.9f}초/60초,실패·cap·재실행0. 생산 RESULT 대기 상태는 보존하고 별도 AUDIT/DECISION에서 PASS를 확정했다.

B135 채택 거절·실제 배포 NO_GAIN,단계②83%(5/6),③~⑥0%대기,최종0%·GOAL 활성은 유지한다. 후속 설계는 B115 prefix 선택/B114·CFOR/B132 부분공유와 가장 가까운 계보부터 대조해야 한다. 실제 경로: {report}; {H}\\DECISION.json 및 CLOSURE.json.
''')
verify(H/'LOCK.json')
paths=sorted([p for p in H.iterdir() if p.is_file()]+[report],key=str)
closure={'schema':'glim.b136.closure.v1','scientific_verdict':'PASS_FROZEN_CONF_DECOMPOSITION','audit_status':'PASS',
    'original_RESULT_status_preserved':result['status'],'mutable_roadmap_excluded':True,
    'files':[{'path':str(p),'sha256':sha(p)} for p in paths]}
save('CLOSURE.json',closure);verify(H/'CLOSURE.json')
artifacts=sum(p.stat().st_size for p in H.iterdir() if p.is_file());assert artifacts<=67108864
print(json.dumps({'status':decision['scientific_verdict'],'lock_files':len(load(H/'LOCK.json')['files']),
    'closure_files':len(paths),'total_child_seconds':total,'peak_measured_bytes':peak,'artifact_bytes_after_closure':artifacts,
    'B119_through_B136_child_seconds':cost['B119_through_B136_measured_child_seconds'],'goal_status':'active','report':str(report)},ensure_ascii=False))
