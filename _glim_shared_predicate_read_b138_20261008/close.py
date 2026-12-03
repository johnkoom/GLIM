"""Close B138 from saved evidence. No model fitting or prediction execution."""
from pathlib import Path
import hashlib, json, shutil
import numpy as np

H = Path(__file__).resolve().parent
ROOT = H.parent
PREV = ROOT / '_glim_output_node_role_b137_20261007'
REPORT = ROOT / 'GLIM_공유조건Read_B138_비용이득과동결관계품질_2026-10-08.md'
ROADMAP = ROOT / 'GLIM_관계발견에서_Transformer비교까지_순차로드맵_2026-09-28.md'
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(name, value):
    p = H / name
    assert not p.exists(), p
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

def write(p, value):
    assert not p.exists(), p
    p.write_text(value, encoding='utf-8')

def verify_lock():
    entries = load(H / 'LOCK.json')['files']
    for entry in entries:
        assert sha(entry['path']) == entry['sha256'], entry['path']
    assert len(entries) == 840
    return len(entries)

verify_lock()
r = load(H / 'RESULT.json')
a = load(H / 'AUDIT.json')
b = load(H / 'BENCHMARK.json')
main = load(H / 'WATCH_01_run.json')
audit = load(H / 'WATCH_02_audit.json')
previous_cost = load(PREV / 'COST.json')
previous_decision = load(PREV / 'DECISION.json')
assert a['status'] == 'PASS'
assert not r['numerical_quality_gate']
assert r['proposed_verdict'] == 'NO_GAIN_IN_FROZEN_FOREST_SCOPE'
assert r['source_B137_MODEL_sha256'] == sha(PREV / 'MODEL.json')
assert previous_decision['unit_execution_status'] == 'TERMINAL_TIME_LIMIT_WITH_PARTIAL_AUDIT'
assert not (PREV / 'RESULT.json').exists()
for watch in (main, audit):
    assert watch['exit_code'] == 0 and watch['stopped_for'] is None
assert len(list(H.glob('WATCH_*_START.json'))) == 2
total = main['seconds'] + audit['seconds']
peak = max(w[k] for w in (main, audit) for k in ('peak_working_set_bytes', 'max_sampled_private_bytes', 'peak_pagefile_bytes'))
assert total < 60 and peak < 268435456
combined = previous_cost['total_child_seconds'] + total
ratio = b['old_median'] / b['compiled_median']
common = b['common_data_and_codec_setup_seconds']
with_common_ratio = (common + b['old_median']) / (common + b['compiled_median'])

# Decompose existing saved scores by a partition fixed by the PROP tree.
model = load(PREV / 'MODEL.json')['PREFIX_REL_TRUE']
def selected_conditions(tree):
    if 'condition' not in tree:
        return []
    return [tree['condition']] + sum((selected_conditions(t) for t in tree['children']), [])
relation_C = [c for c, n in enumerate(model['nodes'])
              if any(n['conditions'][i][0] == 'RELATION' for i in selected_conditions(n['tree']))]
assert relation_C == [3, 7, 11]
with np.load(H / 'PREDICTIONS.npz') as z:
    probabilities = z['probability']
    target = z['rows'][:, 2]
    han = (target >= 0xac00) & (target <= 0xd7a3)
    target_C = (target - 0xac00) // 588
    rel_group = han & np.isin(target_C, relation_C)
    gain = np.log2(probabilities[:, 5] / probabilities[:, 0])
    gain_rel = float(gain[rel_group].sum())
    gain_other = float(gain[~rel_group].sum())
    assert abs(float(gain.sum()) - (r['bits'][0] - r['bits'][5])) < 1e-8

save('COST.json', {
    'schema': 'glim.b138.cost.v1',
    'main_seconds': main['seconds'], 'audit_seconds': audit['seconds'],
    'total_child_seconds': total, 'total_child_limit_seconds': 60,
    'main_limit_seconds': 30, 'audit_limit_seconds': 30,
    'peak_measured_bytes': peak, 'memory_limit_bytes': 268435456,
    'artifact_limit_bytes': 67108864,
    'main_attempts': 1, 'audit_attempts': 1, 'child_failures': 0,
    'cap_stops': 0, 'cap_retries': 0,
    'B137_measured_child_seconds': previous_cost['total_child_seconds'],
    'B137_plus_B138_measured_child_seconds': combined,
    'B119_through_B138_measured_child_seconds': previous_cost['B119_through_B137_measured_child_seconds'] + total,
    'B137_main_reruns': 0, 'new_learning_fits': 0,
    'new_adoptions': 0, 'B_scored': False,
    'benchmark_scope': b['scope'], 'benchmark_repeats': b['repeats'],
    'old_median_seconds': b['old_median'], 'compiled_median_seconds': b['compiled_median'],
    'median_time_ratio': ratio, 'common_data_codec_setup_seconds': common,
    'arithmetic_ratio_with_common_setup_added_to_each': with_common_ratio,
    'source_load_transform_compile_store_reload_read_included': True,
    'address_cache_reset': True, 'OS_disk_cache_flushed': False,
    'benchmark_effects': ['unused predicate removal', 'per-forest address sharing', 'per-forest condition sharing', 'physical mask comparison'],
    'effects_individually_isolated': False,
    'source_five_model_json_bytes': b['source_MODEL_json_bytes'],
    'compiled_five_model_json_bytes': b['compiled_all_five_json_bytes'],
    'compiled_primary_json_bytes': b['compiled_primary_json_bytes'],
    'preserved_sources_and_parent_storage_removed': False,
    'benchmark_timings_independently_remeasured': False,
    'preparation_reporting_redteam_walltime_measured': False,
    'whole_LM_or_energy_cost_measured': False,
    'unmeasured_costs_counted_as_zero': False
})
save('ANALYSIS.json', {
    'schema': 'glim.b138.analysis.v1', 'source': 'saved RESULT and PREDICTIONS only',
    'primary_model': r['models'][5],
    'gain_vs_references_bits': [r['bits'][i] - r['bits'][5] for i in r['references']],
    'primary_equals_JAMO': r['bits'][5] == r['bits'][8],
    'primary_worse_SHUFFLE': r['bits'][5] > r['bits'][7],
    'strongest_doc_ci_bits': r['strongest_doc_ci'],
    'relation_bearing_PROP_tree_C_indices': relation_C,
    'relation_bearing_C_groups_gain_BASE_bits': gain_rel,
    'other_groups_gain_BASE_bits': gain_other,
    'group_partition_is_relation_ablation': False,
    'group_partition_is_causal_effect': False,
    'frozen_forest_quality_route_closed': True,
    'shared_Read_reusable_component': True,
    'posthoc_ABS_promotion_or_adoption': False,
    'independent_new_word_or_document_transfer_proven': False
})
write(H / 'REDTEAM_POSTRUN.md', '''# B138 사후 레드팀 검토

기존 읽기 전용 레드팀의 사후 검토를 반영했다. 새 에이전트는 생성하지 않았다.

- LOCK 840개가 일치한다. 본 실행과 독립 감사는 각각 1회이며 재시도는 없다.
- 주 후보는 BASE와 WHOLE_V보다 나쁘다. 가장 강한 대조 대비 문서 신뢰구간도 음수다. TRUE와 JAMO는 같고 SHUFFLE보다 나쁘다.
- ABS의 더 좋은 점수를 사후 주 후보로 바꾸거나 채택하지 않는다. 동결 forest 품질 경로를 종료한다.
- Read 시간 이득은 32 PROP 입력의 세 반복 중앙값이다. 공통 자료·코덱 준비를 더한 산술 비교도 함께 보고한다.
- JSON 축소는 컴파일 표현의 크기다. 보존한 원본·부모·자료·감사까지 포함한 총저장량 축소가 아니다.
- 자연 CONF의 관측 정답 확률·경로와 2개 입력의 균등 dense fixture는 검산했다. 자연 R 전체 합법 출력 dense 검산과 독립 시간 재측정은 하지 않았다.
- 노출된 A 자료 결과를 새 문서 전이로 확대하지 않는다. 원시 RESULT의 감사 대기 표기는 보존하고 AUDIT와 DECISION에 최종 판정을 기록한다.
- B137 시간중단과 그 비용을 보존한다. B138의 완료를 B137이나 최종 GOAL의 완료로 바꾸지 않는다.
''')
write(H / 'NEXT_REQUIREMENTS.md', '''# B138 이후 설계 경계

이번 출력별 조건 forest의 품질 경로는 종료한다. 같은 조건은행·깊이·V분포·시간·혼합계수 수리나 ABS 사후 승격으로 다시 열지 않는다. 공유 Read는 재사용 가능한 실행 부품으로 남긴다.

이번 관계는 두 어절의 글자 성분 일치 조건이다. 이를 문장의 의미 관계나 글림 고유 관계 학습 성공으로 부르지 않는다. 일부 출력군 점수 이득은 관계 제거 대조가 없어 인과 증거가 아니다.

다음 설계에서는 단어 정체성·순서·문맥·조건부 후속 관측이 관계 기록에 남는지부터 검토한다. 먼저 B125~B132의 평균화·표본량·공유 실패와 B85~B87의 상대 규칙·조건부 틀 실패를 대조한다. 잠재군이나 조건표의 이름만 바꾼 반복을 제안하지 않는다.

새 후보의 바뀐 실패 메커니즘이 확인되면 공유 Read를 포함해 학습 → 동결 예측 → 처음 보는 단어군·문서 검증을 하나의 묶음으로 설계한다. 현재는 다음 자연 실험의 가설·계약·실행을 만들지 않았다. 새 원리가 확보됐다고 주장하지 않는다.
''')

table = '\n'.join(f'| {name} | {value:.9f} |' for name, value in zip(r['models'], r['bpc']))
stage_table = '''| 단계 | 달성률 | 상태 |
|---|---:|---|
| ① 비트 표현·합법 구조 | 100% (4/4) | 완료 |
| ② 관계 학습·선택 | 83% (5/6) | 현재 |
| ③ 통합 관계 알고리즘 | 0% | 대기 |
| ④ 구조·연산 이점 | 0% | 대기 |
| ⑤ 일반 예측·확장성 | 0% | 대기 |
| ⑥ Transformer 초과 | 0% | 대기 |'''
report = f'''# B138 공유 조건 Read: 비용 이득과 동결 관계 품질

주 후보의 품질 판정은 **NO_GAIN_IN_FROZEN_FOREST_SCOPE**다. 공유 Read는 제한된 실행 비교에서 비용을 줄였다. 전체 LM 성능·총비용 우위나 글림 고유 우위는 확인하지 않았다. 단계②는 83%(5/6)를 유지한다.

## 글림 비트의 역할과 이번 묶음

canonical 비트 주소의 C·V·T 물리 마스크를 비교한다. forest에서 실제 사용하는 조건만 컴파일하고 입력 주소와 조건 값을 forest 안에서 한 번 계산해 19개 출력 좌표에 공유한다. 비트를 벡터 임베딩의 주소로 바꾸지 않는다.

이번은 새 Read 구현과 B137 동결 모델의 미완료 CONF 평가를 추가 예산으로 이어가는 묶음이다. 새 학습은 없다. B137의 30초 중단 판정은 유지하고 본 실행을 다시 돌리지 않았다. 모든 후보·조건·트리·count·선택·tau64·혼합0.5·품질 문턱은 그대로다.

## 예측 품질

CONF 7문서, 10026글자의 전체 관측 정답 확률을 비교했다. BPC는 낮을수록 좋다. CONF는 반복 노출된 개발 자료다.

| 모델 | BPC |
|---|---:|
{table}

주 후보 PREFIX_REL_TRUE는 BASE보다 {r['bpc'][5]-r['bpc'][0]:.9f} BPC 나쁘다. WHOLE_V보다도 나쁘다. 가장 강한 대조 대비 문서 bootstrap 95% 이득 구간은 {r['strongest_doc_ci']} bit다. 등록 문턱을 통과하지 않았다. TRUE=JAMO이고 SHUFFLE보다 나쁘므로 글림 고유 품질 이득도 없다.

PROP 트리에서 관계 조건을 가진 출력 C군 [3,7,11]의 BASE 대비 합계 이득은 {gain_rel:.9f} bit다. 나머지는 {gain_other:.9f} bit다. 기존 저장 점수를 분해한 결과이며 관계 제거 실험이나 관계 조건의 인과 효과가 아니다. ABS를 사후 주 후보로 승격하거나 채택하지 않는다.

## 비용과 한계

32 PROP 입력·주 후보 19 C 출력·주소 캐시 초기화 3회 비교의 중앙값은 {b['old_median']:.9f}초 → {b['compiled_median']:.9f}초다. 비율은 {ratio:.4f}배다. 원본 읽기·새 컴파일·저장·재읽기·입력 변환·Read를 포함한다. 공통 자료·코덱 준비 {common:.9f}초를 양쪽에 더한 산술 비율은 {with_common_ratio:.4f}배다. OS 디스크 캐시는 비우지 않았다.

불필요한 조건 제거, 입력 주소 공유, 조건 공유, 물리 마스크 비교가 함께 바뀌었다. 이득을 공유 하나에만 돌릴 수 없다. forest 사이에는 조건을 공유하지 않는다. 입력·부모 준비, Python 시작, 전체 LM, 전력까지 포함한 우위는 측정하지 않았다.

5개 모델의 JSON 표현은 {b['source_MODEL_json_bytes']}바이트 → {b['compiled_all_five_json_bytes']}바이트다. 원본·부모·자료·감사 파일을 보존하므로 전체 저장량 감소를 뜻하지 않는다.

본 {main['seconds']:.9f}초 + 독립 감사 {audit['seconds']:.9f}초 = {total:.9f}초 / 60초다. 최대 측정 메모리는 {peak}바이트 / 256MiB다. 본·감사 각각 1회, 자식 오류·자원 중단·재시도 0회다. B137 실패 비용을 포함한 B137+B138 자식 시간은 {combined:.9f}초다. 준비·보고·레드팀 벽시계 시간은 별도로 측정하지 않았다. 미측정 비용을 0으로 세지 않는다.

## 독립 검산

AUDIT=PASS다. 새 core/run을 가져오지 않고 Unicode와 Counter로 동결 모델의 경로와 count를 재구성했다. encoder 11172개, VALUE mask 346332개, CONF 확률 90234개, 경로 189905개를 확인했다. 최대 확률 log2 오차는 {a['max_probability_log2_error']:.3e}다. PROP 부모 재구성 1회이며 새 학습 탐색 재생은 0회다.

2개 실제 입력 × 11172개 합법 한글 × 5개 모델의 균등 dense fixture 111720개도 확인했다. C 질량 보존·빈 count의 BASE 일치·대상 밖 BASE 일치를 확인했다. 자연 R의 전체 합법 출력 dense 검산은 아니다. 저장 benchmark 경로는 확인했지만 시간을 독립 재측정하지 않았다. B 자료 실행·새 채택은 0회다. LOCK 840개와 원시 파일을 보존했다.

## 다음 판단과 순차 단계

이번 forest 품질 경로를 종료한다. 공유 Read는 후속 후보에 재사용한다. 다음은 단어 정체성·순서·문맥을 남기는 관계 기록이 과거 B125~B132 공유 실패 및 B85~B87 상대 규칙 실패와 어떻게 다른지 설계 검토부터 한다. 다음 자연 가설·계약·실행은 아직 없다.

{stage_table}

달성률은 체크리스트다. 성능·성공 확률·목표까지의 거리가 아니다. 선행 단계가 완료되기 전에는 후속 단계 달성률을 올리지 않는다. 최종 목표 0%, 실행 GOAL 활성이다.

근거: 같은 폴더의 RESULT.json, AUDIT.json, BENCHMARK.json, COST.json, ANALYSIS.json, DECISION.json, LOCK.json, CLOSURE.json. 원시 RESULT의 감사 대기 표기는 수정하지 않고 최종 판정을 DECISION에 분리한다.
'''
write(REPORT, report)
save('DECISION.json', {
    'schema': 'glim.b138.decision.v1', 'unit_execution_status': 'COMPLETE',
    'scientific_verdict': 'NO_GAIN_IN_FROZEN_FOREST_SCOPE', 'audit_status': 'PASS',
    'cost_verdict': 'LIMITED_32_PROP_ROW_COMPILED_READ_GAIN',
    'B137_terminal_status_preserved': previous_decision['unit_execution_status'],
    'B137_main_reruns': 0, 'CONF_score_continuation_with_additional_budget': True,
    'new_learning_fits': 0, 'new_adoptions': 0, 'B_scored': False,
    'B135_adoption_verdict_preserved': 'NO_GAIN_IN_JOINT_ROLE_STAGE_SCOPE',
    'previous_goal_turn_classification': 'progress', 'current_goal_turn_classification': 'progress',
    'new_authoritative_evidence': 'Frozen CONF quality refuted; compiled physical-mask Read equivalent and faster in registered 32 PROP row scope.',
    'continuous_redteam_reused': True, 'redteam_preexecution_review': 'COMPLETE_READ_ONLY',
    'redteam_postrun_review': 'COMPLETE_READ_ONLY', 'new_redteam_agents': 0,
    'native_exclusive_quality_proven': False, 'whole_LM_cost_advantage_measured': False,
    'transformer_comparison_executed': False, 'frozen_forest_quality_route_closed': True,
    'shared_Read_reusable_component': True, 'posthoc_ABS_promotion_or_adoption': False,
    'next_decision': 'Review context-preserving relation records against B125-B132 and B85-B87 before a new frozen prediction/transfer bundle.',
    'next_natural_contract_created': False, 'next_natural_execution_started': False,
    'whole_goal_status': 'active', 'stage2_percent': 83, 'stage2_checklist': '5/6',
    'stage3_through_6': '0 waiting', 'ultimate_goal_percent': 0, 'report': str(REPORT)
})

backup = Path(str(ROADMAP) + '.before-b138-20261008.bak')
assert not backup.exists()
shutil.copyfile(ROADMAP, backup)
head = f'''# B138 최신 상태 · 2026-10-08

동결 forest CONF 품질은 NO_GAIN_IN_FROZEN_FOREST_SCOPE, 독립 AUDIT=PASS다. 주 후보 8.554564783 BPC, BASE 8.553922495 BPC이며 TRUE=JAMO, SHUFFLE보다 나쁘다. 이 forest 품질 경로는 종료하고 ABS 사후 승격은 하지 않는다.

공유 물리 마스크 Read는 32 PROP 입력 3회 중앙값 0.127755100초 → 0.036382500초, {ratio:.4f}배다. 공통 자료·코덱 준비를 더한 산술 비율은 {with_common_ratio:.4f}배다. 컴파일·저장·재읽기를 포함하나 전체 LM·글림 고유·에너지 우위는 미측정이다. 공유만의 인과 효과도 분리하지 않았다.

새 학습·B·채택·B137 본 재실행은 0회다. B137의 시간중단 판정은 보존하고 추가 CONF 평가 비용을 별도 기록했다. B138 자식 {total:.9f}초/60초, B137+B138 {combined:.9f}초다. LOCK 840개·기존 레드팀 사전/사후 검토를 보존한다.

공유 Read는 재사용한다. 다음은 단어 정체성·순서·문맥을 남기는 기록과 B125~B132, B85~B87 실패의 차이부터 검토한다. 다음 자연 가설·계약·실행은 없다. ①100%(4/4), ②83%(5/6), ③~⑥0% 대기, 최종0%·실행 GOAL 활성이다. 아래 항목은 각 작성 시점의 기록이다.

근거: {REPORT.name}

'''
ROADMAP.write_text(head + ROADMAP.read_text(encoding='utf-8-sig'), encoding='utf-8')
verify_lock()
files = sorted([p for p in H.iterdir() if p.is_file() and p.name != 'CLOSURE.json'] + [REPORT], key=str)
save('CLOSURE.json', {
    'schema': 'glim.b138.closure.v1', 'lock_files_verified': 840,
    'files': [{'path': str(p), 'sha256': sha(p), 'bytes': p.stat().st_size} for p in files],
    'mutable_roadmap_included': False, 'original_RESULT_audit_pending_status_preserved': True,
    'B137_original_time_limit_preserved': True,
    'artifact_bytes_excluding_closure': sum(p.stat().st_size for p in H.iterdir() if p.is_file())
})
closure = load(H / 'CLOSURE.json')
for entry in closure['files']:
    assert sha(entry['path']) == entry['sha256'], entry['path']
artifact_bytes = sum(p.stat().st_size for p in H.rglob('*') if p.is_file())
assert artifact_bytes < 67108864
print(json.dumps({'lock_files_verified': 840, 'closure_files_verified': len(closure['files']),
                  'artifact_bytes': artifact_bytes, 'total_child_seconds': total,
                  'B137_plus_B138_seconds': combined, 'median_time_ratio': ratio,
                  'common_added_ratio': with_common_ratio,
                  'verdict': 'NO_GAIN_IN_FROZEN_FOREST_SCOPE', 'goal_status': 'active'}))
