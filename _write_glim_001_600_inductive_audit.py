#!/usr/bin/env python3
"""Write the GLIM 001-600 inductive audit from the reproducible evidence index.

The ledger is deliberately conservative.  It distinguishes saved measurements,
historical judgment cards, runnable designs, and unused experiment numbers.  The
scientific synthesis is written by hand below; the repetitive ledger is rendered
from `_glim_experiment_evidence_index.json` so every statement remains traceable.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
INDEX = ROOT / "_glim_experiment_evidence_index.json"
OUTPUT = ROOT / "GLIM_001_600_귀납총분석_2026-08-15.md"
HISTORY_COMMIT = "0446671^"


PHASES = [
    (1, 31, "고정 이진 동역학과 의미 조립의 첫 벽"),
    (32, 90, "Boolean foundry: 조합식 대량 탐색"),
    (91, 101, "역할 조립과 GLIM3-101 기준점"),
    (102, 150, "외부 구조 기억·역할 주소·자연 신호"),
    (151, 200, "라우터·저수지·세포·규칙 재탐색"),
    (201, 280, "CCTC 관계 기질의 발견과 엄격한 통제"),
    (281, 337, "CCTC cash-in 장기 실패"),
    (338, 405, "후보 누출 제거와 GLIM 합법 연산 탐색"),
    (406, 489, "XNOR 출력·주의·관측 후속값"),
    (490, 506, "이진화 이식과 반복 수술"),
    (507, 599, "번호 공백"),
    (600, 600, "GLIM3-101 웹앱 기준점"),
]


# Pivotal entries receive a human-written causal conclusion.  Other entries are
# still listed, but are summarized conservatively from their saved verdict/card.
OVERRIDES: dict[str, str] = {
    "GLIM3_001": "기억 사용 자체는 확인됐지만 상태가 고정점으로 몰려 반복과 BPC가 함께 무너졌다. '기억이 있음'과 '언어에 쓸 수 있음'은 다른 문제라는 첫 증거다.",
    "GLIM3_002": "사건 상태를 더해도 반복 고정점은 남았다. 상태 종류를 늘리는 것만으로 자기회귀 동역학이 좋아지지 않았다.",
    "GLIM3_003": "학습 가능한 이진 전이는 오히려 짧은 순환을 강하게 만들었다. 자유로운 이산 전이가 곧 좋은 언어 동역학은 아니다.",
    "GLIM3_005": "정확한 6비트 단어·프레임 주소와 연상 레지스터가 GLIM3의 살아남은 골격이 됐다. 다만 주소 정확성과 생성 의미는 별개였다.",
    "GLIM3_006": "가역 CA는 완주 증거가 없고 실행이 중단됐다. 가역성만으로 망각·언어 기울기를 만들 수 없었다.",
    "GLIM3_007": "샘플링은 궤도를 빠져나왔지만 greedy는 반복했다. 출력 온도가 본체의 나쁜 동역학을 가릴 수 있음을 확인했다.",
    "GLIM3_008": "혁신 항은 BPC를 거의 보존했지만 반복을 해결하지 못했다. 출력 다양성 주입은 의미 엔진이 아니었다.",
    "GLIM3_014": "정수 mass-rotor가 반복 탈출에는 성공했다. 이는 학습 본체가 아니라 생성기의 유효한 수술로 분류해야 한다.",
    "GLIM3_018": "정수 Q6 readout의 정확 실행을 확인했다. 비트슬라이스 구현 가능성의 증거이지 의미 성능 증거는 아니다.",
    "GLIM3_019": "packed bit-slice가 기준 구현과 일치했다. 이진 추론의 공학 자산으로 남았다.",
    "GLIM3_021": "2천 스텝으로 늘리자 초기 이점이 유지되지 않았다. 짧은 스카우트 승리를 스케일 승리로 부르면 안 된다는 경고다.",
    "GLIM3_022": "직접 XNOR 관계가 BPC는 거의 건드리지 않고 prefix 신호를 만들었다. 짧고 정확한 관계 경로는 가능했다.",
    "GLIM3_023": "공유 투영은 BPC를 낫게 했지만 관계 신호를 씻었다. 압축 표현과 구조 보존 사이의 충돌이 드러났다.",
    "GLIM3_028": "관계 반감기 4/16의 짧은 두 창이 선택됐다. 무한 기억보다 제한된 다중 시간척도가 맞았다.",
    "GLIM3_030": "2천 스텝에서 BPC와 반복은 통과했으나 장기 의미 게이트까지 이어지지 않았다. 국소 관계 보조기의 한계다.",
    "GLIM3_031": "5천 스텝 최종 의미 게이트에서 실패했다. 이 실험 이후 101 골격의 앵커는 남았지만 '의미 해결' 주장은 닫혔다.",
    "GLIM3_092": "원래 구현은 dead read라 무효였다. 연결한 92B는 의미 신호를 조금 냈지만 hard overwrite가 BPC를 크게 망쳤다.",
    "GLIM3_092B": "레지스터를 실제로 연결하자 신호는 생겼으나 BPC 세금이 더 컸다. 외부 기억을 hidden에 덮어쓰면 본체 보정이 깨진다.",
    "GLIM3_095": "정확한 GLIM 비트 정렬이 scrambled보다 나빴다. GLIM 코드의 모양 자체가 의미 유사도를 준다는 가설에 직접 반례다.",
    "GLIM3_098": "현재 상태와 기억 상태를 역할별로 조립하자 BPC와 의미 프로브가 동시에 소폭 개선됐다. 101로 이어진 가장 건강한 내부 결합이었다.",
    "GLIM3_099": "지속 관계 상태의 추가 이득은 거의 없었다. 관계를 오래 누적하는 것보다 짧게 선택하는 편이 낫다는 증거다.",
    "GLIM3_100": "데이터를 두 배로 늘려 역할 조립 이득은 재현됐지만 절대 의미 점수는 여전히 음수였다. 기전 소유권은 있었고 크기는 부족했다.",
    "GLIM3_101": "100M/200M에서 완주한 순수 이진 기준점(BPC 약 3.58)이다. 이후 실험의 출발점이지 의미 해결본은 아니다.",
    "GLIM3_103B": "방향 있는 외부 관계 기억은 통과했다. GLIM은 거리보다 정확한 방향·주소 연산에서 강했다.",
    "GLIM3_103G": "정확한 프레임 역할 복원은 통과했다. 구조화된 주소의 보존 능력은 확실하지만 자유 언어 의미와는 구분해야 한다.",
    "GLIM3_103N": "새 집합에서도 sealed 구조 replay를 통과한 후보였다. 다만 합성 구조 QA의 성공이며 자연 생성의 성공은 아니었다.",
    "GLIM3_104A": "정확한 순서 단어 전이는 통과했다. GLIM 주소를 순서 있는 키로 쓰는 방향이 살아남았다.",
    "GLIM3_104F": "강한 matched control 아래 문맥 전달이 남았다. 정확 주소 경로가 단순 빈도 대조보다 나은 경우가 있음을 확인했다.",
    "GLIM3_104I": "필요할 때만 여는 포인터 압축은 통과했다. 상시 혼합보다 희소한 호출이 맞았다.",
    "GLIM3_105A": "packed exact route는 작동했지만 문맥 의미로 전이되지 않았다. 운반로와 선택기는 별도 문제다.",
    "GLIM3_106E": "순환 스케일 기전 자체는 확인됐다. 그러나 기전 존재가 다음 토큰 품질을 보장하지 않았다.",
    "GLIM3_106G": "dyadic decay가 BPC를 개선했지만 관계 점수는 chance였다. 이진 반감기는 압축/최적화 자산이지 의미 엔진 단독해답은 아니다.",
    "GLIM3_106H": "dyadic channel gain도 BPC는 개선했지만 관계는 chance였다. 시간척도와 의미 선택을 분리해야 한다.",
    "GLIM3_109B": "한 번 본 관계를 정확히 재생하는 연산은 통과했다. 관측 사건의 exact replay는 반복적으로 살아남는다.",
    "GLIM3_109C": "명시적 정의 그래프는 통과했다. 외부에서 구조를 주면 GLIM 주소 체계가 잘 운반한다.",
    "GLIM3_109D": "정확 sense ledger는 통과했다. 하지만 의미를 스스로 발견한 것이 아니라 주어진 의미를 보존한 결과다.",
    "GLIM3_109E": "질의 게이트 replay 통합은 작동했다. 이후 내부 컴파일 실패는 '저장/조회'와 '자율 획득'의 간극을 보여준다.",
    "GLIM3_110A": "정확 frame decoder 후보가 통과했다. 출력의 합법성·정확 주소 복원은 해결 가능했다.",
    "GLIM3_110B": "독립 확인에서도 frame decoder가 재현됐다. 구조 디코더 자산으로 확정했다.",
    "GLIM3_110C": "packed exact decoder까지 일치했다. 실행 공학은 성공했지만 semantic geometry 후속은 실패했다.",
    "GLIM3_111": "패자부활전에서 semantic 본선 승격은 0개였다. 약한 신호를 조합한다고 강한 의미가 되지 않았다.",
    "GLIM3_114C": "raw4 관계 스케일은 통과했다. 제한된 평가축에서의 구조 신호다.",
    "GLIM3_114D": "raw4 semantic event replay는 통과했지만 독립 인간 기준 114E를 못 넘었다. 합성 대리점수의 한계다.",
    "GLIM3_121B": "trigger-only exact address는 통과했다. 정확한 호출 조건을 외부에서 주면 읽기는 안정적이다.",
    "GLIM3_127": "확대한 T1 규칙은 통과했다. 규칙 검출 성공이며 LM의 의미 학습 성공은 아니다.",
    "GLIM3_129": "event graph 연결성은 확인됐다. 그래프를 만들 수 있다는 것과 정답을 선택한다는 것은 별개였다.",
    "GLIM3_134": "자연 문장에서 사건 인스턴스 역할 읽기가 통과했다. 구조 추출선의 실제 자연 신호 중 하나다.",
    "GLIM3_135": "role→101 분리 lane이 통과했다. 본체를 오염시키지 않는 별도 경로가 유리했다.",
    "GLIM3_136": "독립 시간축 end-to-end 재현이 통과했다. 짧은 구조 경로의 재현성은 확보됐다.",
    "GLIM3_138": "배포판은 gold semantics가 필요해 실패했다. 사람 라벨을 제거하면 사라지는 성공은 의미 엔진이 아니다.",
    "GLIM3_144": "turn-addressed event가 통과했다. 화자·턴처럼 명시적 주소가 있는 문제에서 GLIM의 장점이 살아났다.",
    "GLIM3_150": "통합 self-test는 통과했지만 외부 규칙/구조에 의존했다. 구조 시스템 완성이지 BPC 돌파가 아니었다.",
    "GLIM3_200": "151~200을 정리했으나 승격은 없었고 150만 보존했다. 새로운 정보 없이 라우터만 바꾸는 계열이 닫혔다.",
    "GLIM3_203": "초기 carrier 통과는 203V 공정 대조에서 무효화됐다. 합성 세계의 성공을 자연 소유권으로 오인한 사례다.",
    "GLIM3_203V": "공정 대조가 이전 carrier 이득을 지웠다. 대조군 설계가 아이디어보다 중요했던 전환점이다.",
    "GLIM3_221B": "자연 데이터에서 C2 상한과 평가기를 고정했다. 이후 CCTC 실험의 기준선 자산이다.",
    "GLIM3_237A": "자연 subject trace가 공식 점수를 올렸다. 200~337 구간의 드문 실제 증가 중 하나다.",
    "GLIM3_238A": "predicate suffix가 공식 점수를 올렸다. 작은 자연 신호라도 엄격한 독립 검증을 거치면 자산이 됐다.",
    "GLIM3_245A": "block equality hash가 재현됐다. GLIM의 정확 equality/address 연산이 다시 살아남았다.",
    "GLIM3_246A": "integer excess relation이 통과했다. 연속 유사도보다 이산 관계·초과량이 안정적이었다.",
    "GLIM3_267A": "lossless CCTC가 독립 통과했다. 관계 기질은 얻었지만 268의 101 통합에서 현금화되지 않았다.",
    "GLIM3_268": "CCTC를 101에 붙이자 실패했다. 옆에서 맞는 관계 분포를 hidden/body가 자동으로 흡수하지 못했다.",
    "GLIM3_276A": "non-backtracking CCTC가 독립 통과했다. 관계 그래프의 유효 자산으로 남았다.",
    "GLIM3_280A": "전체 후보·미본 조건의 엄격한 계약을 통과했다. 후보 누출을 막는 평가 기준을 확립했다.",
    "GLIM3_321Q": "CCTC 데이터 스케일 법칙은 통과했지만 322A의 1G/2G 상대 우위는 실패했다. 보조 점수의 스케일과 LM 성능 스케일은 달랐다.",
    "GLIM3_330P": "정확 가속기가 약 20배 빨라졌다. 계산 자산이지만 점수 엔진은 아니었다.",
    "GLIM3_334P": "full-vocab AUC가 크게 올랐다. 관계 순위 신호는 강했지만 뒤의 독립 성능 cash-in은 실패했다.",
    "GLIM3_337P": "두-anchor 활성은 재현됐지만 337A에서 독립 성능 증가로 이어지지 않았다. 활성률은 효용이 아니다.",
    "GLIM3_338A": "자동 조각을 자연 출력에 직접 현금화할 점수 경로가 없어 NO_SCORE로 끝났다.",
    "GLIM3_338B": "부분열 격자도 성능 점수까지 연결되지 않았다. 338P의 구조 PASS를 상속해 성공으로 세면 안 된다.",
    "GLIM3_338P": "가변 frame chunk의 구조 신호는 독립 재현됐다. 그러나 338A/B가 보여주듯 자연 LM cash-in은 별개였다.",
    "GLIM3_341A": "2GB open-vocab에서도 AUC는 나아졌으나 최종 스케일 게이트는 실패했다. 관계 측정치만 커졌다.",
    "GLIM3_384P": "58비트 합법공간에서 C/J/T 블록 교환의 가역 군 연산을 증명했다. 합법 운반자는 만들었지만 어떤 donor가 맞는지 고르는 의미 selector는 없었다.",
    "GLIM3_408P": "row-wise Q3/XNOR 출력이 통과했다. joint token head를 유지한 이진 출력은 가능했다.",
    "GLIM3_409A": "Q3/XNOR 출력의 본선 이득을 확인했다. 독립 비트 BCE가 아니라 학습된 joint register를 보존한 것이 핵심이다.",
    "GLIM3_411P": "dense STE XNOR 출력이 통과했다. 출력 이진화의 실용 경로가 하나 더 생겼다.",
    "GLIM3_412A": "dense XNOR 출력 본선이 재현됐다. 이진화 자체보다 어디를 어떤 계약으로 이진화하느냐가 중요했다.",
    "GLIM3_486S": "과거에 관측한 상태의 실제 후속값을 읽는 캐시는 품질 신호를 냈다. '비슷한 글자'가 아니라 '비슷한 문맥의 관측 후속'이 맞았다.",
    "GLIM3_488P": "질량을 보존한 학습 부호 관계가 신호를 유지했다. 후보 의미거리가 아니라 인과적 소유권을 학습한 경우다.",
    "GLIM3_489A": "독립 판에서 BPC를 약 0.058 개선하고 packed XNOR가 정확했다. 400번대에서 가장 강한 자연 next-token 양성 증거다.",
    "GLIM3_491S": "좋은 관계값을 A/B hidden 기억에 직접 주입하자 BPC가 폭발했다. 외부 기억은 hidden이 아니라 logit에서 섞어야 한다는 강한 증거다.",
    "GLIM3_492R": "좋은 관계 분포를 마지막 층에 증류해도 실패했다. 작은 내부 경로가 이미 보정된 본체 분포를 흉내 내지 못했다.",
    "GLIM3_493": "native relation memory는 활성됐지만 shuffled/state 대조보다 못했다. 작동 여부와 GLIM 소유권은 다르다.",
    "GLIM3_494": "self-supervised pointer의 질량 신호는 컸지만 관계 부호가 바뀌지 않았다. 읽기는 했어도 학습이 선택기를 바꾸지 못했다.",
    "GLIM3_496": "단일 source attention은 ownership을 배웠지만 깨끗한 101보다 BPC가 나빴다. 정확 선택은 넓은 문맥을 대체하지 못했다.",
    "GLIM3_497": "multi-source graph는 넓어졌지만 잡음까지 모아 더 나빠졌다. 넓은 문맥과 희소 exact memory를 같은 통에 넣으면 안 됐다.",
    "GLIM3_500L": "seed×anneal 판은 tanh 구배·불공정 hard-step 때문에 무효였다. 이진화 경로 실험의 계약부터 다시 세우게 했다.",
    "GLIM3_501L": "공정한 float→hard anneal도 약 +1.89 BPC 세금으로 실패했다. 마지막 순간 sign으로 굳히는 방식은 안 맞았다.",
    "GLIM3_502L": "LayerNorm 뒤 sign, 진폭 복원, recurrent heart 보호를 이식해 세금을 약 +1.66으로 줄였다. 실패 속에서도 올바른 이진화 규칙을 추출했다.",
    "GLIM3_503": "50M Colab에서 좋은 seed가 scratch보다 약 0.187 BPC 나았다. 네이티브/QAT와 초기화가 이진 학습의 필수조건임을 확인했다.",
    "GLIM3_504": "2-step end-to-end 검증뿐이라 성능 판정 근거가 아니다. 실행 가능성과 성능을 분리한다.",
    "GLIM3_505": "사용자 Colab 로그에서 full 양념이 vanilla보다 약 0.0266 BPC 좋았고 FIX가 반복을 크게 낮췄다. BPC 개선은 작고 FIX는 생성 수술이다.",
    "GLIM3_506": "1000-step 공개 로그에서 decay-only와 full의 차이는 약 0.0017 BPC였다. 나머지 양념 대부분의 순효과가 작다는 초기 증거다.",
    "GLIM3_600": "GLIM3-101+FIX 웹앱 기준점이다. FIX는 반복을 줄였지만 문장의 의미 연결을 만들지는 못했다.",
    "GLIM3_601": "다음-concept 보조 정확도는 올랐지만 최종 BPC는 기준보다 나빠졌다. 보조 과제를 푼 것이 언어 확률 개선으로 전환되지 않았다.",
    "GLIM3_602": "별도 binary token-address table은 자연 next-token 소유 신호가 없었다. 주소를 추가하는 것과 본체가 주소를 읽는 것은 다르다.",
    "GLIM3_603": "과거 상태의 실제 후속값을 읽어 약 0.07 BPC를 개선했지만 생성 의미는 여전히 나빴다. 강한 보조기이지 의미 본체는 아니다.",
    "GLIM3_604": "OOV·획 프로브는 구조 신호를 보였지만 zero-shot LM 입력 이득은 없었다. 프로브와 언어 성능을 분리한다.",
    "GLIM3_605": "held-out ㅋ 계열의 초기 신호가 최종 판에서 유지되지 않았다.",
    "GLIM3_606": "patch 경로의 이득은 약 0.007 BPC로 작고 반복은 나빠졌다. 승격할 크기가 아니었다.",
    "GLIM3_607": "언어학·뇌인지 첫 후보는 자연 BPC 관문을 못 넘었다.",
    "GLIM3_608": "후보 기전이 공정 대조에서 자연 BPC 소유권을 못 보였다.",
    "GLIM3_609": "후보 기전이 공정 대조에서 자연 BPC 소유권을 못 보였다.",
    "GLIM3_610": "후보 기전이 공정 대조에서 자연 BPC 소유권을 못 보였다.",
    "GLIM3_611": "exact 5-gram 주소 기억은 강한 독립 확률 모델이 됐다. exact chunk가 similarity memory보다 맞다는 증거다.",
    "GLIM3_612": "101과 exact memory의 혼합이 16K 토큰에서 약 0.283 BPC를 개선했다. 다만 token-id n-gram 대조가 없어 GLIM 고유성은 미확정이다.",
    "GLIM3_613": "정답을 보지 않는 familiarity gate가 고정 혼합보다 약 0.0133 BPC 더 나았다. 마지막 확률 중재가 유효했다.",
    "GLIM3_614": "6-gram backoff가 5-gram hybrid보다 약 0.0166 BPC 더 좋았지만 메모리는 약 553MB였다.",
    "GLIM3_615": "word-boundary 조립은 약 0.0066 BPC와 860MB로 비용 대비 실패했다.",
    "GLIM3_616": "GLIM58 Hamming similarity memory가 shuffled와 같았다. exact 주소는 살고 비트 거리는 죽는 법칙을 재확인했다.",
    "GLIM3_617": "문맥 작용자 metric만으로는 자연 LM 성능 결론이 남지 않았다.",
    "GLIM3_618": "predictive-equivalence automaton이 random projection 대조를 이기지 못했다.",
    "GLIM3_619": "legal tensor lift의 수학·rank는 성립했지만 초기 성능 관문은 대박이 아니었다.",
    "GLIM3_620": "successor retrieval engine은 등록 관문에서 kill됐다.",
    "GLIM3_621": "비가환 program의 B와 shuffled C가 사실상 같았다. 구현은 작동했지만 GLIM 프로그램이 성능을 소유하지 않았다.",
}


VERDICT_OVERRIDES: dict[str, str] = {
    "GLIM3_001": "LANGUAGE_FAIL",
    "GLIM3_002": "EVENT_STATE_REPETITION_FAIL",
    "GLIM3_003": "PREDICTIVE_TRANSITION_CYCLE_FAIL",
    "GLIM3_005": "BINARY_LANGUAGE_ANCHOR_RETAINED",
    "GLIM3_006": "INCOMPLETE_INTERRUPTED",
    "GLIM3_007": "DIAGNOSTIC_INCONCLUSIVE",
    "GLIM3_008": "BINARY_INNOVATION_REPETITION_FAIL",
    "GLIM3_014": "INTEGER_MASS_ROTOR_ESCAPE_PASS",
    "GLIM3_018": "INTEGER_Q6_READOUT_PASS",
    "GLIM3_019": "PACKED_BITSLICE_REFERENCE_PASS",
    "GLIM3_021": "TWO_K_TEACHER_SCALING_FAIL",
    "GLIM3_022": "DIRECT_XNOR_RELATION_PASS",
    "GLIM3_023": "SHARED_PROJECTION_RELATION_REJECT",
    "GLIM3_028": "FROZEN_HORIZON_COMPOSITION_CANDIDATE",
    "GLIM3_030": "SHORT_HORIZON_RELATION_2K_PASS",
    "GLIM3_031": "SHORT_HORIZON_RELATION_5K_FAIL",
    "GLIM3_092": "INVALID_DEAD_READ_PATH",
    "GLIM3_092B": "CONNECTED_REGISTER_TRADEOFF_FAIL",
    "GLIM3_095": "ALIGNED_BITS_LOSE_TO_SCRAMBLED",
    "GLIM3_098": "ROLE_ASSEMBLY_HEALTHY_SIGNAL",
    "GLIM3_099": "PERSISTENT_STATE_NO_GAIN",
    "GLIM3_100": "ROLE_ASSEMBLY_2X_DATA_PASS",
    "GLIM3_101": "BINARY_100M_BASELINE_COMPLETE",
    "GLIM3_103B": "DIRECTED_RELATION_MEMORY_PASS",
    "GLIM3_103G": "EXACT_FRAME_ROLE_RECONSTRUCTION_PASS",
    "GLIM3_103N": "SEALED_STRUCTURAL_REPLAY_JACKPOT_CANDIDATE",
    "GLIM3_104A": "EXACT_ORDERED_WORD_TRANSITION_PASS",
    "GLIM3_104F": "MATCHED_CONTEXT_TRANSFER_PASS",
    "GLIM3_104I": "ON_DEMAND_POINTER_COMPRESSION_PASS",
    "GLIM3_105A": "PACKED_EXACT_ROUTE_PASS_SEMANTIC_FAIL",
    "GLIM3_106E": "RECURRENT_SCALE_MECHANISM_PASS",
    "GLIM3_106G": "DYADIC_DECAY_BPC_PASS_RELATION_FAIL",
    "GLIM3_106H": "DYADIC_GAIN_BPC_PASS_RELATION_FAIL",
    "GLIM3_109B": "ONE_SHOT_RELATION_REPLAY_PASS",
    "GLIM3_109C": "EXPLICIT_DEFINITION_GRAPH_PASS",
    "GLIM3_109D": "EXACT_SENSE_LEDGER_PASS",
    "GLIM3_109E": "QUERY_GATED_REPLAY_PASS",
    "GLIM3_110A": "EXACT_FRAME_DECODER_PASS",
    "GLIM3_110B": "EXACT_FRAME_DECODER_CONFIRM_PASS",
    "GLIM3_110C": "PACKED_EXACT_DECODER_PASS",
    "GLIM3_111": "REPECHAGE_ZERO_PROMOTION",
    "GLIM3_114C": "RAW4_RELATION_SCALE_PASS",
    "GLIM3_114D": "RAW4_EVENT_REPLAY_PASS_PROXY_ONLY",
    "GLIM3_121B": "TRIGGER_ONLY_EXACT_ADDRESS_PASS",
    "GLIM3_127": "EXPANDED_T1_RULE_PASS",
    "GLIM3_129": "EVENT_GRAPH_CONNECTIVITY_PASS",
    "GLIM3_134": "NATURAL_EVENT_ROLE_READ_PASS",
    "GLIM3_135": "ROLE_TO_101_SPLIT_LANE_PASS",
    "GLIM3_136": "INDEPENDENT_TIME_E2E_REPLICATION_PASS",
    "GLIM3_138": "DEPLOYMENT_FAIL_GOLD_SEMANTICS",
    "GLIM3_144": "TURN_ADDRESSED_EVENT_PASS",
    "GLIM3_150": "RULE_SCAFFOLD_SELFTEST_PASS_ONLY",
    "GLIM3_200": "ZERO_PROMOTION_KEEP_150",
    "GLIM3_203": "INVALIDATED_BY_FAIR_CONTROL",
    "GLIM3_203V": "FAIR_CONTROL_INVALIDATES_CARRIER",
    "GLIM3_221B": "NATURAL_EVAL_AND_C2_UPPER_BOUND_PASS",
    "GLIM3_237A": "OFFICIAL_SCORE_INCREASE_PASS",
    "GLIM3_238A": "OFFICIAL_SCORE_INCREASE_PASS",
    "GLIM3_245A": "BLOCK_EQUALITY_HASH_REPLICATION_PASS",
    "GLIM3_246A": "INTEGER_EXCESS_RELATION_PASS",
    "GLIM3_267A": "LOSSLESS_CCTC_INDEPENDENT_PASS",
    "GLIM3_268": "CCTC_TO_101_INTEGRATION_FAIL",
    "GLIM3_276A": "NONBACKTRACKING_CCTC_INDEPENDENT_PASS",
    "GLIM3_280A": "STRICT_UNSEEN_ALL_CANDIDATE_PASS",
    "GLIM3_321Q": "CCTC_DATA_SCALING_PASS_ONLY",
    "GLIM3_330P": "EXACT_ACCELERATOR_PASS",
    "GLIM3_334P": "FULL_VOCAB_AUC_PASS",
    "GLIM3_337P": "TWO_ANCHOR_ACTIVATION_PASS_ONLY",
    "GLIM3_338A": "NO_SCORE",
    "GLIM3_338B": "NO_SCORE",
    "GLIM3_338P": "VARIABLE_FRAME_CHUNKS_STRUCTURAL_PASS",
    "GLIM3_341A": "OPEN_VOCAB_SCALE_FAIL",
    "GLIM3_384P": "LEGAL_OPERATOR_PASS_SELECTOR_MISSING",
    "GLIM3_408P": "ROWWISE_Q3_XNOR_OUTPUT_PASS",
    "GLIM3_409A": "Q3_XNOR_OUTPUT_MAINLINE_PASS",
    "GLIM3_411P": "DENSE_STE_XNOR_OUTPUT_PASS",
    "GLIM3_412A": "DENSE_XNOR_OUTPUT_MAINLINE_PASS",
    "GLIM3_486S": "OBSERVED_SUCCESSOR_CACHE_SIGNAL",
    "GLIM3_488P": "MASS_PRESERVING_SIGN_RELATION_PASS",
    "GLIM3_489A": "INDEPENDENT_QUALITY_AND_PACKED_PASS",
    "GLIM3_491S": "HIDDEN_MEMORY_SCALE_DESTRUCTION_FAIL",
    "GLIM3_492R": "RELATION_DISTILLATION_FAIL",
    "GLIM3_493": "NATIVE_RELATION_MEMORY_CONTROL_FAIL",
    "GLIM3_494": "POINTER_MASS_WITHOUT_SIGN_LEARNING_FAIL",
    "GLIM3_496": "OWNERSHIP_PASS_CLEAN_BPC_FAIL",
    "GLIM3_497": "MULTISOURCE_NOISE_FAIL",
    "GLIM3_500L": "INVALID_ANNEAL_CONTRACT",
    "GLIM3_501L": "FAIR_FLOAT_TO_HARD_FAIL",
    "GLIM3_502L": "BINARY_TAX_REDUCED_NOT_CLOSED",
    "GLIM3_503": "SEED_WINS",
    "GLIM3_504": "SMOKE_ONLY_NO_PERFORMANCE_CLAIM",
    "GLIM3_505": "BLACK_MAGIC_REPEAT_SURGERY_PASS",
    "GLIM3_506": "USER_LOG_NO_ABLATION_GAIN_YET",
    "GLIM3_600": "APP_BASELINE_ONLY",
    "GLIM3_601": "BINARY_NCP_NO_GAIN",
    "GLIM3_602": "BINARY_ADDRESS_NO_SIGNAL",
    "GLIM3_603": "BINARY_SUCCESSOR_MEMORY_BPC_SIGNAL",
    "GLIM3_604": "STRUCTURE_PROBE_PASS_ZERO_SHOT_LM_FAIL",
    "GLIM3_605": "HELDOUT_K_FINAL_FAIL",
    "GLIM3_606": "PATCH_GAIN_TOO_SMALL",
    "GLIM3_607": "NO_GAIN",
    "GLIM3_608": "NO_GAIN",
    "GLIM3_609": "NO_GAIN",
    "GLIM3_610": "NO_GAIN",
    "GLIM3_611": "EXACT_CHUNK_MEMORY_PASS",
    "GLIM3_612": "HYBRID_EXACT_MEMORY_SIGNAL",
    "GLIM3_613": "TARGET_FREE_FAMILIARITY_GATE_SIGNAL",
    "GLIM3_614": "SIXGRAM_INCREMENTAL_PASS",
    "GLIM3_615": "WORD_BOUNDARY_COST_FAIL",
    "GLIM3_616": "GLIM_SIMILARITY_EQUALS_SHUFFLE_FAIL",
    "GLIM3_617": "NO_DECISIVE_NATURAL_RESULT",
    "GLIM3_618": "NO_GLIM_CODE_ADVANTAGE",
    "GLIM3_619": "STRUCTURAL_PASS_PERFORMANCE_KILL",
    "GLIM3_620": "SUCCESSOR_RETRIEVAL_KILL",
    "GLIM3_621": "GLIM3_621_KILL_PROGRAM_UNUSED",
}


GRADE_OVERRIDES: dict[str, tuple[str, str]] = {
    "GLIM3_505": ("A-", "사용자 Colab 원시로그"),
    "GLIM3_506": ("A-", "사용자 Colab 원시로그"),
    "GLIM3_601": ("A-", "사용자 Colab 원시로그"),
    "GLIM3_603": ("A-", "사용자 Colab 원시로그+로컬 결과"),
    "GLIM3_606": ("A-", "사용자 Colab 원시로그"),
}


METRIC_OVERRIDES: dict[str, str] = {
    "GLIM3_001": "BPC=4.7502; memory gain=+0.4502; repeat4=0.6838",
    "GLIM3_098": "BPC gain≈+0.0113; semantic gain≈+0.0059",
    "GLIM3_100": "BPC gain≈+0.0173; semantic gain≈+0.0112; absolute semantic margin<0",
    "GLIM3_101": "100M validation BPC=3.5835698; parameters≈20.7M",
    "GLIM3_334P": "full-vocab AUC 0.80946→0.87846",
    "GLIM3_384P": "C/J/T block operator: reversible and legal-frame preserving; selector unresolved",
    "GLIM3_489A": "BPC 3.44977→3.39172; gain=+0.05805; packed XNOR error=0",
    "GLIM3_491S": "BPC 3.40141→4.32798 (hidden injection collapse)",
    "GLIM3_505": "BPC 3.45373→3.42716; gain=+0.02657; repeat4 0.4372→0.0656(FIX)",
    "GLIM3_506": "step1000 D=4.08860; F=4.08686; F-D=+0.00174",
    "GLIM3_601": "final A=3.58365; B=3.59255; gain=-0.00890",
    "GLIM3_603": "step4000 A=3.62486; B=3.55590; gain=+0.06896",
    "GLIM3_606": "step1000 A=3.65855; B=3.65152; gain=+0.00702",
    "GLIM3_612": "16K tokens: 101=3.59378; hybrid=3.31043; gain=+0.28335",
    "GLIM3_613": "constant hybrid=3.28385; gated=3.27058; incremental gain=+0.01327",
    "GLIM3_614": "5-gram hybrid=3.36319; 6-gram hybrid=3.34663; gain=+0.01656; 552.9MB",
    "GLIM3_621": "A=6.20383; B=6.28283; shuffled C=6.28275; B-C≈-0.00008",
}


def compact(value: str, limit: int = 250) -> str:
    value = re.sub(r"\s+", " ", value.strip())
    value = re.sub(r"^#+\s*", "", value)
    return value if len(value) <= limit else value[: limit - 1] + "…"


def clean_markdown(value: str) -> str:
    value = compact(value)
    value = value.strip("`*_>|- ")
    value = re.sub(r"\[([^]]+)]\([^)]*\)", r"\1", value)
    return compact(value)


def title_for(record: dict[str, Any]) -> str:
    titles = [clean_markdown(x) for x in record.get("titles", [])]
    titles = [x for x in titles if x]
    if not titles:
        return "제목을 복원하지 못함"
    def score(title: str) -> tuple[int, int]:
        penalty = 0
        if re.search(r"(?i)(결과\s*판정|실행\s*카드|one.cell|runner|finalize|result)", title):
            penalty += 3
        if len(title) < 18:
            penalty += 2
        return penalty, len(title)
    return min(titles, key=score)


def evidence_grade(record: dict[str, Any]) -> tuple[str, str]:
    if record["id"] in GRADE_OVERRIDES:
        return GRADE_OVERRIDES[record["id"]]
    evidence = record.get("evidence", [])
    measured = [e for e in evidence if e.get("kind") == "result_json" and e.get("top_level_verdict")]
    if measured:
        return "A", "저장 결과+최종 판정"
    logs = [e for e in evidence if e.get("kind") == "log_or_text_result" and e.get("metric_lines")]
    if logs:
        return "A-", "원시 로그/수치"
    judgments = [
        e for e in evidence
        if e.get("kind") in {"historical_document", "document"}
        and (e.get("explicit_verdicts") or e.get("key_sections"))
    ]
    if judgments:
        return "B", "판정 문서"
    if any(e.get("kind") == "source" for e in evidence):
        return "C", "코드/설계만"
    return "D", "증거 부족"


def candidates(record: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for e in record.get("evidence", []):
        if e.get("kind") == "result_json" and e.get("top_level_verdict"):
            out.append(e["top_level_verdict"])
        if e.get("kind") == "result_json":
            for value in e.get("verdicts", []):
                value = clean_markdown(value)
                if value and value not in out:
                    out.append(value)
        if e.get("kind") in {"historical_document", "document"}:
            for value in e.get("explicit_verdicts", []):
                value = clean_markdown(value)
                if value and value not in out:
                    out.append(value)
        if e.get("kind") in {"historical_document", "document", "log_or_text_result"}:
            for value in e.get("result_lines", []):
                if not re.search(r"(?i)(\[FINAL]|\[VERDICT]|판정\s*[:：]|verdict\s*[:：])", value):
                    continue
                value = clean_markdown(value)
                if value and value not in out:
                    out.append(value)
    return out


def choose_verdict(record: dict[str, Any]) -> str:
    if record["id"] in VERDICT_OVERRIDES:
        return VERDICT_OVERRIDES[record["id"]]
    values = candidates(record)
    if not values:
        return "결과 미확정"
    def verdict_score(value: str) -> tuple[int, int]:
        upper = value.upper()
        score = 20
        if re.fullmatch(r"[A-Z0-9_+.-]{4,}", value):
            score -= 8
        if any(x in upper for x in ("INVALID", "KILL", "FAIL", "PASS", "NO_GAIN", "PROMOTE", "JACKPOT", "SIGNAL")):
            score -= 6
        if len(value) > 140:
            score += 8
        if value in {"게이트", "판정", "PASS", "FAIL"}:
            score += 5
        return score, len(value)
    return compact(min(values, key=verdict_score), 170)


def outcome_class(verdict: str) -> str:
    upper = verdict.upper().replace(" ", "_")
    if any(x in upper for x in ("INVALID", "UNTRAINED", "INTERRUPTED", "무효")):
        return "무효"
    if any(x in upper for x in ("KILL", "FAIL", "STOP", "REJECT", "NO_GAIN", "NO_SIGNAL", "TOO_SMALL", "EQUALS_SHUFFLE", "NO_GLIM_CODE_ADVANTAGE", "LOSE", "ZERO_PROMOTION", "실패", "기각")):
        return "실패"
    if any(x in upper for x in ("PASS", "PROMOTE", "JACKPOT", "WIN", "SIGNAL", "통과", "승격")):
        return "통과"
    if any(x in upper for x in ("PARK", "INCONCLUSIVE", "NO_DECISIVE", "NO_SCORE", "CANDIDATE", "BASELINE", "SMOKE_ONLY", "NOT_CLOSED", "NO_ABLATION_GAIN_YET", "보류")):
        return "보류"
    return "미확정"


def metric_for(record: dict[str, Any]) -> str | None:
    if record["id"] in METRIC_OVERRIDES:
        return METRIC_OVERRIDES[record["id"]]
    chosen: list[str] = []
    preferred = re.compile(r"(?i)(final|summary|quality|comparison|heldout|validation|gain|bpc|accuracy|auc|repeat)")
    rejected = re.compile(r"(?i)(curve\[0\]|curve\[1\]|config|threshold|gate|limit|chance)")
    for e in record.get("evidence", []):
        if e.get("kind") != "result_json":
            continue
        rows = e.get("metrics", [])
        rows = sorted(rows, key=lambda row: (not bool(preferred.search(row["path"])), bool(rejected.search(row["path"]))))
        for row in rows:
            path = row["path"]
            if rejected.search(path):
                continue
            value = row["value"]
            if isinstance(value, float):
                rendered = f"{value:.6g}"
            else:
                rendered = str(value)
            item = f"{path}={rendered}"
            if item not in chosen:
                chosen.append(item)
            if len(chosen) >= 3:
                return "; ".join(chosen)
    if chosen:
        return "; ".join(chosen)
    for e in record.get("evidence", []):
        for line in e.get("metric_lines", [])[:3]:
            line = clean_markdown(line)
            if (
                line
                and len(line) <= 220
                and re.search(r"(?:\d+\.\d+|[%→=]|\|)", line)
                and not re.search(r"(?i)(목표|해야\s*한다|게이트|gate|기준)", line)
            ):
                return line
    return None


def extracted_lesson(record: dict[str, Any], outcome: str) -> str:
    if record["id"] in OVERRIDES:
        return OVERRIDES[record["id"]]
    wanted_heading = re.compile(r"(?i)(원인|해석|결론|교훈|진짜 실패|왜)")
    for e in record.get("evidence", []):
        for heading, lines in e.get("key_sections", {}).items():
            if not wanted_heading.search(heading):
                continue
            for raw in lines:
                line = clean_markdown(raw)
                if len(line) >= 20 and not re.search(r"(?i)(gate|관문|모두 통과|해야 한다|기준)", line):
                    return line
    if outcome == "통과":
        return "등록된 해당 구조/프로브 관문은 통과했다. 별도 자연 BPC 증거가 없으면 언어모델 전체 승리로 확대하지 않는다."
    if outcome == "실패":
        return "등록 관문을 넘지 못했다. 이 구현은 승격 근거가 되지 못했으며, 같은 정보로 배선만 바꾸는 후속은 새 가설로 보지 않는다."
    if outcome == "무효":
        return "아이디어보다 실행·대조 계약이 먼저 깨져 기전 판정에 쓸 수 없다."
    if outcome == "보류":
        return "약한 신호는 있으나 독립 재현 또는 절대 성능 관문이 부족해 보류한다."
    return "코드나 카드만 남고 믿을 만한 완주 판정이 없어 결론을 만들지 않는다."


def evidence_paths(record: dict[str, Any], limit: int = 3) -> str:
    def priority(e: dict[str, Any]) -> tuple[int, int, str]:
        rank = {"result_json": 0, "log_or_text_result": 1, "historical_document": 2, "document": 3, "source": 4}.get(e.get("kind"), 9)
        return rank, 0 if e.get("origin") == "worktree" else 1, e["path"]
    paths: list[str] = []
    for e in sorted(record.get("evidence", []), key=priority):
        path = e["path"]
        if e.get("origin") == "git_deleted":
            path = f"git {HISTORY_COMMIT}:{path}"
        if path not in paths:
            paths.append(path)
        if len(paths) >= limit:
            break
    return "; ".join(f"`{path}`" for path in paths)


def render_variant(record: dict[str, Any]) -> list[str]:
    verdict = choose_verdict(record)
    outcome = outcome_class(verdict)
    grade, grade_text = evidence_grade(record)
    lines = [
        f"- **{record['id']} · {title_for(record)}**",
        f"  - 판정: **{outcome}** — `{verdict}` · 증거 {grade}({grade_text})",
    ]
    metric = metric_for(record)
    if metric:
        lines.append(f"  - 핵심 수치: {metric}")
    lines.append(f"  - 귀납: {extracted_lesson(record, outcome)}")
    lines.append(f"  - 근거: {evidence_paths(record)}")
    return lines


def phase_for(number: int) -> str:
    for left, right, name in PHASES:
        if left <= number <= right:
            return name
    raise AssertionError(number)


def original_glim_ledger(records: list[dict[str, Any]]) -> list[str]:
    by_number = defaultdict(list)
    for record in records:
        if record["family"] == "GLIM" and 1 <= record["number"] <= 60:
            by_number[record["number"]].append(record)
    lessons = {
        1: "방향 채널과 구조 보조손실로 GLIM 구조를 보존하려 했지만 후속 감사에서 Transformer 몸통에 붙인 GLIM 기여는 0에 가까웠다.",
        2: "3-phase event encoder와 RWKV를 결합해 최초 언어 골격을 만들었다. 구조 부품의 가치는 이후 제거 ablation으로 다시 판정했다.",
        3: "state passing을 더해 생성 상태를 넘겼지만 장거리 의미 연결을 해결하진 못했다.",
        4: "squared ReLU를 넣었으나 후속 주력 구조에 독립 자산으로 남지 않았다.",
        5: "syllable mixer를 추가했지만 나중에 제거돼도 성능 골격이 살아 비필수로 판정됐다.",
        6: "단어조립 Mamba와 문맥 RWKV를 분리했지만 v10에서 Mamba를 빼도 살아남아 조립 Mamba는 핵심이 아니었다.",
        7: "경계를 의미 commit 신호로 썼지만 v9 제거판이 살아 의미 연결의 원인이 아니었다.",
        8: "FiLM+Mamba+commit을 합쳤으나 후속 제거 실험이 복잡성 대부분을 걷어냈다.",
        9: "commit을 제거해도 골격이 유지됐다. 명시적 경계 commit 가설을 닫았다.",
        10: "Mamba까지 제거한 FiLM+RWKV가 살아남았다. 덜어낼수록 본체가 선명해진 첫 전환점이다.",
        11: "prompt anchor memory를 넣었지만 의미·장거리 문제를 해결하는 지속 자산이 되지 못했다.",
        12: "slow semantic memory도 결정적 의미 개선을 만들지 못했다.",
        13: "SpikeGPT식 뒷방 이식은 승격하지 않았다.",
        14: "자모분리·임베딩·LIF·pooling을 걷고 raw GLIM bits+RWKV를 남겼다. 이후 주력 골격의 출발점이다.",
        15: "공명장으로 의미 창발을 노렸지만 memorization 외 의미 연결은 0이었다.",
        16: "field-first 공명으로 순서를 바꿔도 결과가 바뀌지 않았다.",
        17: "future summary 공명도 자연 의미 연결을 만들지 못했다.",
        18: "Hebbian 시냅스 기억은 저장 신호는 만들었지만 다음 글자 의미 성능으로 현금화되지 않았다.",
        19: "semantic gravity field는 의미 공간을 만들지 못했다.",
        20: "비트 겹침을 의미 유사도로 썼지만 실패했다. 훗날 Hamming/GLIM similarity 실패들과 같은 계열이다.",
        21: "GLIM 비트를 SDM 주소로 썼지만 fuzzy 주소가 의미 selector가 되지 못했다.",
        22: "GLIM-BPE 2.7778이 Unicode BPE 2.7596에 져 조립 코드가 BPE 자체를 이기진 못했다.",
        23: "내부 BPE state merge도 의미·BPC 본선을 바꾸지 못했다.",
        24: "MegaByte식 비트 패치 계층은 승격하지 않았다.",
        25: "future-equivalence field도 memorization과 의미 연결의 간극을 못 넘었다.",
        26: "공명/장 계열을 떠나 단순 언어몸통으로 넘어가는 과도기 결과다. 독립 최종 기전으로는 남지 않았다.",
        27: "71차원 GLIM 입력+spike LM이 PPL 약 10.83을 만들며 단순 본체의 실용 기준을 세웠다.",
        28: "RWKV fast path를 붙여 문맥 처리를 강화했다.",
        29: "state passing과 추가 학습으로 EP3 PPL 약 8.69까지 내렸다.",
        30: "입력 통제에서 GLIM 8.74, matched 8.38, standard 8.37, random 8.30으로 GLIM이 최하위였다. 입력 코드 모양 자체의 우월 가설을 직접 꺾었다.",
        31: "minimal ablation에서 `bits58_nolif`가 이겼다. LIF보다 raw 58bit와 단순 MLP가 맞았다.",
        32: "3-layer MLP는 상태 크기가 약 155배 폭주해 실패했다. 깊이보다 조건과 폭이 문제였다.",
        33: "58bit+noLIF+1-linear+RWKV6L을 고정해 GLIM60으로 이어지는 본체를 확정했다.",
        34: "decay spread와 비한글 인코딩을 손봤지만 direct-w 조건수 자체는 남아 훗날 log-decay가 다시 필요했다.",
        35: "50M→200M 데이터 확장으로 BPC를 내렸다. 구조 발명보다 데이터 효과가 컸다.",
        36: "decay 상한 clamp로 상태 폭주를 막았다. 안정화 자산이지 scaling slope 해결은 아니었다.",
        37: "200M→400M 확장으로 다시 성능을 내렸지만 Transformer와의 격차 감소가 드러나기 시작했다.",
        38: "생성 state rescale이 폭주를 줄였다. 학습 알고리즘이 아니라 추론 안정화다.",
        39: "장기 half-life 상한을 조정해 긴 꼬리를 점검했다. 단일 상한 수리만으로 중간 시간척도 부족은 안 고쳐졌다.",
        40: "POWER median ablation으로 decay 분포를 조정했으나 log-space 학습 전의 제한된 수리였다.",
        41: "EP2로 학습량 부족을 검사했다. 더 오래 학습하는 것만으로 구조적 scaling 약세가 사라지지 않았다.",
        42: "기능기호·반복·주제유지 평가 하네스를 고정했다. 생성 인상과 BPC를 분리하는 자산이다.",
        43: "50/100/200/400M scaling curve를 처음 고정해 GLIM의 약한 기울기를 드러냈다.",
        44: "Transformer 대조에서 우위가 +0.344→+0.227→+0.111→+0.025로 줄었고 추정 교차점은 약 442M이었다. 현재 프로젝트의 핵심 문제를 확정했다.",
        45: "같은 Transformer 몸통에서 입력 substrate 소유권을 감사했다. GLIM의 저데이터 절편과 body scaling을 분리하는 판이다.",
        46: "파일 번호는 46이지만 내용은 v43 scaling curve다. 새 독립 실험으로 이중계산하지 않는다.",
        47: "R-derived relation geometry를 측정한 진단판이다. 관계 측정이 곧 LM 성능은 아니었다.",
        48: "clean 2G continuation에서 BPC 2.9896을 얻었다. 옛 1G probe 2.5027과 데이터 분포가 달라 숫자를 직접 합치면 안 된다.",
        49: "A~C decay/역할 후보는 실패했고, 49D의 exact finite role replay만 구조적으로 통과했다. 49E 통합은 다시 실패했다.",
        50: "2G exact role replay는 통과했지만 생성은 거의 안 바뀌었다. 역할을 저장하는 것과 언어 품질은 별개였다.",
        51: "분해형 역할결속 계열은 실패했다.",
        52: "쌍대 역할표현 대조학습도 승격하지 않았다.",
        53: "사건국소 역할축 결속은 자연 LM 이득을 만들지 못했다.",
        54: "전역 나침반+사건 현지지도 두 열쇠도 최종 selector 문제를 못 풀었다.",
        55: "55A/F exact 외부 n-gram ledger와 55D local joint는 구조적으로 살았지만 B/C/E의 본체 통합·근사는 실패했다.",
        56: "3박 연결혼합은 반복은 줄였지만 BPC에서 실패했다.",
        57: "ledger gate가 자연 성능 관문을 못 넘었다.",
        58: "로컬 일부 BPC 신호는 있었지만 2G에서 규모 착시로 판정됐다.",
        59: "후속 통합판도 실패했다.",
        60: "60A hidden ledger feedback은 2.9126→2.9145로 악화됐다. 60B 역할선 한정과 60G 계층 exact 주소는 구조만 통과했고 C~F는 실패했다. exact 장부는 외부에 둘 때만 안전했다.",
    }
    lines = ["## 원조 GLIM 1~60", ""]
    for number in range(1, 61):
        variants = sorted(by_number.get(number, []), key=lambda r: r["suffix"])
        if not variants:
            lines.append(f"- **GLIM {number:02d}** — 현재/역사 인덱스에서 직접 증거 없음.")
            continue
        titles = "; ".join(title_for(r) for r in variants[:3])
        paths = evidence_paths(variants[0], limit=1)
        lines.append(f"- **GLIM {number:02d}** — {titles}")
        lines.append(f"  - 귀납: {lessons[number]}")
        lines.append(f"  - 근거: {paths}")
    lines += [
        "",
        "이 구간의 인과 결론은 세 줄이다. ① 1~14에서 부품을 계속 덜어내며 **58비트 입력+MLP+RWKV**가 남았다. ② 15~25의 공명·Hebbian·중력·SDM·BPE 계열은 memorization은 만들었지만 의미 연결을 만들지 못했다. ③ 34~48의 decay·문맥·데이터 스케일링은 BPC를 실제로 내렸지만 Transformer보다 기울기가 약했고, 49~60의 role/ledger는 외부 exact 장부만 살고 hidden 통합은 죽었다.",
        "",
    ]
    return lines


def glim2_ledger(records: list[dict[str, Any]]) -> list[str]:
    by_number = defaultdict(list)
    for record in records:
        if record["family"] == "GLIM2" and 1 <= record["number"] <= 7:
            by_number[record["number"]].append(record)
    lessons = {
        1: "독립 bit BCE와 고정 codebook head가 참패했다. 출력은 58개 비트가 아니라 2,561-way joint 제약으로 배워야 한다.",
        2: "이진 출력·표현 계열의 중간 확인판이다. 최종 판단은 01/05/06의 joint-output 결과를 우선한다.",
        3: "가중치 이진화 세금은 위치마다 달랐고 body/채널 혼합이 가장 비쌌다. 전부 sign은 금지다.",
        4: "활성값까지 무차별 sign하면 세금이 더 커졌다. 정규화 뒤 sign과 진폭 복원이 필요하다.",
        5: "초·중·종 독립/chain 출력도 joint 음절 softmax에 졌다. 조립성은 주소·backoff에 쓰고 주 출력 제약은 유지해야 한다.",
        6: "50M에서 보인 sandwich 세금이 200M에서 더 커졌다. 이진화는 스케일업할수록 저절로 따라잡지 않는다.",
        7: "PTQ는 완전히 무너졌고 native/QAT가 훨씬 나았다. 굳힌 뒤 고치는 것이 아니라 굳힌 조건에서 배워야 한다.",
    }
    lines = ["## GLIM2 01~07", ""]
    for number in range(1, 8):
        records_n = sorted(by_number.get(number, []), key=lambda r: r["suffix"])
        if not records_n:
            lines.append(f"- **GLIM2 {number:02d}** — 직접 증거 없음. 귀납: {lessons[number]}")
            continue
        title = "; ".join(title_for(r) for r in records_n)
        lines.append(f"- **GLIM2 {number:02d}** — {title}")
        lines.append(f"  - 귀납: {lessons[number]}")
        lines.append(f"  - 근거: {evidence_paths(records_n[0])}")
    lines.append("")
    return lines


def header(record_count: int, historical_count: int, used_numbers: int, variant_count: int) -> list[str]:
    return f"""# GLIM 001~600 귀납 총분석 — 실패 찾기가 아니라 되는 알고리즘 찾기

작성일: 2026-08-15  
범위: 원조 GLIM 1~60, GLIM2 01~07, GLIM3 001~600, GLIM3 601~621 및 현재 GLIM mainline 61~114 교차검증  
목표: 각 실험의 **입력 가설 → 조작 → 관측 결과 → 다음 실험에 남긴 법칙**을 연결해 GLIM58에 맞는 알고리즘을 도출한다.

## 먼저 답

600번을 모으면 “GLIM 비트로 의미 거리를 직접 재자”가 아니라 다음 식이 남는다.

> **GLIM58은 의미 벡터가 아니라 충돌 없는 조립식 주소다.**  
> 넓은 통계 문맥은 다중 반감기 본체가 맡고, GLIM 주소는 관측 사건의 exact 소유권과 초·중·종 계층 backoff를 맡는다. 둘은 hidden에서 섞지 말고 마지막 joint-token 확률에서 신뢰도로 중재해야 한다.

즉, 지금까지 빠진 것은 또 다른 비트 유사도식이 아니라 **넓은 문맥 엔진과 정확 주소 기억을 서로 망가뜨리지 않고 합치는 잔차 중재식**이다.

## 증거 범위와 신뢰도

- 인덱스 레코드: {record_count}개, 삭제 전 Git 판정/카드 복원: {historical_count}개.
- GLIM3 001~600 중 실제 번호 사용: {used_numbers}개, 접미사 포함 실험 레코드: {variant_count}개, 번호 미사용/직접 증거 없음: {600-used_numbers}개.
- 접미사 A/B/P/Q/R/S/L 등은 별도 실험으로 보존하되 같은 번호 아래 묶었다.
- **A** 저장 JSON/원시 로그, **B** 판정 문서, **C** 코드·카드만, **D** 증거 없음으로 구분한다.
- PASS는 세 종류다: 구조 연산 통과, 대리 프로브 통과, 자연 LM 성능 통과. 앞의 둘을 BPC/의미 승리로 올려 쓰지 않았다.
- 505·506·601·603 일부 수치는 이 대화에서 사용자가 제공한 Colab 로그가 원천이라 로컬 파일만 있는 항목보다 따로 표시했다.

## GLIM58 자체 감사에서 고정된 사실

- 11,172개 한글 음절에서 `phi`는 충돌 0의 가역 주소다. 길이 prefix를 빼면 2,172개 충돌이 생긴다.
- 전체 코드 행렬은 자모 one-hot의 선형상 `X=F A`에 놓이고 수치오차는 약 `3.49e-14`다. centered rank는 37, effective rank는 약 20.4이며 상수 bit도 5개다. 즉 58개의 자유 의미축이 아니다.
- PPMI 의미거리 설명력은 GLIM Hamming `R²≈0.76%`, 단순 자모 공유 `R²≈1.27%`였다. GLIM의 고정 비트거리를 의미 엔진으로 쓸 근거가 약하다.
- OOV 프로브도 종성 `0.2300`, 자모 최대공유 `0.2288`, GLIM Hamming `0.2193`, random `0.1465`였다. 구조 신호는 있지만 GLIM 거리의 독점 신호는 아니었다.
- 축 기여는 종성 `+0.332σ`, 중성 `+0.193σ`, 초성 `+0.177σ`였다. 따라서 부분주소 backoff를 시험할 순서는 T→J→C가 합리적이다.
- v48 decay는 median half-life `0.7745 token`, 약 87%가 즉시망각 쪽이고 5~50 token lane이 거의 비어 있었다. log-decay가 반복해서 이긴 이유와 맞는다.
- 50/100/200/400M에서 Transformer 대비 GLIM 우위가 `+0.344,+0.227,+0.111,+0.025`로 줄었다. GLIM slope는 doubling당 약 `-0.0883`, Transformer는 `-0.1958`이었다.

주근거는 `GLIM1 총감사 — ㅣ=1, ㅇ=0에서 언어모델까지.pdf`, 수식 교차검증은 `GLIM_맞는_수식_2026-08-13.md`, decay 교차검증은 `GLIM_DECAY_REPARAM_인수인계_코덱스.md`다.

## 600번이 가리키는 일곱 법칙

1. **거리보다 주소다.** GLIM Hamming의 의미 설명력은 약했고, bit 정렬은 scrambled에 지기도 했다. 반대로 equality hash, 프레임 역할, 턴 주소, 관측 후속값처럼 exact 소유권을 묻는 실험은 반복해서 살았다.
2. **출력은 끝까지 joint여야 한다.** 독립 bit BCE와 초·중·종 분해 출력은 크게 졌다. Q3/XNOR도 2,561개 token register의 joint 경쟁을 보존했을 때만 살았다.
3. **시간은 로그 격자여야 한다.** 직접 decay는 중간 반감기를 거의 만들지 못했다. `s=log2(tau)`와 4/16·T256→512처럼 여러 시간척도를 강제로 배치한 실험만 일관되게 좋아졌다.
4. **외부 기억을 hidden에 붓지 마라.** 92B, 491S, 492R, 497에서 본체의 보정된 스케일이 깨졌다. exact memory는 별도 확률/로그잇으로 두고 마지막에만 섞어야 한다.
5. **좋은 memory value는 '비슷한 글자'가 아니라 '실제로 관측한 후속값'이다.** 486~489와 603, 611~614가 같은 방향을 가리킨다. GLIM58 유사도 memory 616은 shuffled와 같았다.
6. **이진화는 위치 계약이다.** cold hard/PTQ/무차별 sign은 죽었다. 정규화 뒤 sign, 진폭 복원, 좋은 seed/QAT, recurrent decay heart 보호, packed joint output은 살았다.
7. **운반자·선택기·현금화를 분리해야 한다.** 합법 가역 연산, 관계 그래프, AUC, 활성률이 통과해도 자연 next-token BPC가 오르지 않는 경우가 대부분이었다. 최종 판정은 같은 토큰·같은 문맥·독립 heldout의 BPC와 생성이다.

## 600번 벽의 수학적 정체

`phi`는 11,172개 한글 음절에서 일대일이다. 따라서 그 음절 집합에서 full 58비트 주소를 **exact equality로만** 쓰는 임의 알고리즘 `F(phi(x))`에는 언제나 똑같은 token-ID 알고리즘 `F'(id(x))`가 존재한다. 같은 비한글 처리까지 맞춘 닫힌 어휘에서는 두 알고리즘의 예측이 bit-exact하게 같아질 수밖에 없다.

여기서 지금까지의 양자택일이 생겼다.

- full 주소를 exact로 쓰면 안전하지만 token ID의 재표기라 통계 성능 이득이 없다.
- 고정 Hamming/겹침으로 이웃을 만들면 공유는 생기지만 그 기하가 의미와 거의 무관해 성능이 죽는다.

그러므로 GLIM 고유 이득이 나올 수 있는 곳은 셋뿐이다. **① 초·중·종 부분주소의 학습된 계층 공유, ② 학습에 없던 글자의 조립식 backoff, ③ 저장·연산 비용.** 이 셋을 쓰지 않은 “GLIM 전용 exact 엔진”은 이름만 GLIM이고 수학적으로 token ID 엔진이다.

## 도출 알고리즘: GLIM-AREM

이름: **GLIM Addressed Residual Episodic Mixer**. 새 마법 이름이 아니라, 살아남은 기전만 한 식에 묶은 후보다.

### 1. 두 평면

- 통계 평면: log-half-life recurrent body가 넓은 문맥·문법을 담당한다.
- 주소 평면: `a_t = phi(x_t)`를 절대 학습으로 씻지 않고 full key와 C/J/T(초성/중성/종성) 부분 key로 보존한다.

`phi`의 Hamming 거리는 의미 점수로 쓰지 않는다. 주소 equality와 초/중/종의 **정확한 부분키**만 쓴다.

### 2. 다중 시간척도 본체

```text
tau_i = 2 ** s_i
w_i   = -ln(2) / tau_i
h_t^i = Mix_i(h_(t-1)^i, x_t; w_i)
```

완전 이산판은 반감기 `2^k` 레인별로 shift/saturating update를 쓴다. 모든 레인을 같은 주기로 리셋하지 않는다.

### 3. exact episodic key와 residual payload

```text
K_n(t) = PACK(phi(x_(t-n+1)), ..., phi(x_t)),  n in {{2,3,4,5,6}}
K_n^S(t) = PACK(PROJECT_S(phi(x_(t-n+1:t)))), S in {{C,J,T,CJ,JT,CT}}
C_n[K_n(t), y_t] += 1
S_n[K_n(t), y_t] += q(log p_body(y_t | h_t))
R_n[K,y] = Q(log p_memory(y | K) - S_n[K,y] / C_n[K,y])
```

`p_memory`는 611~614처럼 Witten-Bell/backoff로 만든다. `R`은 전 어휘 dense 벡터가 아니라 그 key 뒤에서 실제 관측된 `y`만 갖는 sparse 정수표다. `PACK`을 hash로 줄일 때도 원래 key를 대조해 충돌을 허용하지 않는다. 저장값은 raw 빈도가 아니라 **같은 exact 사건에서 memory가 body보다 더 아는 양**이다. 그러면 body가 이미 아는 흔한 패턴을 두 번 세지 않고 exact 사건·희귀 꼬리만 맡는다.

### 4. target-free 중재와 joint 출력

```text
g_n(t) = sigmoid(a_n*log(1+count_n) + b_n*margin_n
                 + c_n*H(p_body) - d_n*H(p_memory) - e_n*collision_n)
logit(y) = logit_body(y) + sum_n g_n(t) * R_n[K_n(t), y]
p(y) = softmax_joint(logit(y))
```

중재 입력은 다음 정답을 보면 안 된다. full key의 지지가 충분하면 token-ID exact memory와 똑같이 동작한다. 지지가 부족할 때만 C/J/T exact quotient 중 heldout에서 검증된 경로를 열고, 그 경로는 희귀/OOV 위치에서만 쓴다. 독립 bit 출력은 쓰지 않는다.

### 5. 이진 실행 계약

- 주소·키 비교: packed XOR/XNOR의 popcount를 연속 유사도로 쓰지 않고, 전 비트 일치 여부만 **exact equality gate**로 쓴다.
- memory: 정수 count와 offline 계산된 Q6 log-ratio 잔차, saturating add. 추론 때 log 연산은 없다.
- body weight: 좋은 float/6-bit seed에서 QAT, `sign(LN(x)) * alpha`; decay exponent/누산기는 보호하거나 dyadic 정수화.
- output: 408~412식 packed joint Q3/XNOR register. 58개 독립 BCE 금지.
- 결합: hidden addition 금지. 오직 final joint logit residual.

### 6. 이 후보가 기존 실패와 다른 한 점

이 조각들이 전부 새것인 건 아니다. 401P는 CCTC 대여자 잔차, 422P는 GLIM58 구조 출력잔차, 444R은 오차가 모집하는 관계차선, 453R은 Q6 delta residual, 493P는 토착 관계기억을 시험했고 모두 품질에서 실패했다. 공통적으로 **관계/구조 유사도를 payload로 쓰거나 hidden 안에서 함께 자라게 했다.** 603도 nearest hidden successor를 hidden에 넣었다. 반대로 611~613은 final probability 혼합으로 크게 살았지만 raw n-gram과 body가 아는 양을 중복 계산했다.

GLIM-AREM의 아직 안 닫힌 조합은 **exact n-gram 주소 + 학습된 C/J/T quotient backoff + 같은 key에서 측정한 body 대비 log-ratio 잔차 + frozen body + final joint logit + target-free gate**다. 491S의 scale 파괴와 612의 중복 확률을 동시에 피하려는 설계다. full-key 부분은 token ID memory와 동형이고, 오직 quotient/OOV 부분만 GLIM 고유 주장이다. 따라서 완전 신종 원리라는 주장이 아니라, 과거 양성 결과와 실패 원인을 동시에 만족하는 미시험 조합이라는 주장만 한다.

이 설계가 아직 2.91이나 1.5를 이긴다는 증거는 없다. 다만 600번 중 서로 독립적으로 반복된 양성 기전을 가장 적게 모순시키는 단일 후보다.

## 단 한 판의 반증 실험

같은 GLIM60/현 mainline body를 얼리고 다음 다섯 팔만 비교한다.

- A: body only.
- B: token-ID exact residual memory.
- C: GLIM full-address exact residual memory. **B와 bit-exact해야 하는 동형성 self-test**다.
- D: GLIM full+학습된 C/J/T quotient residual memory(GLIM-AREM 후보).
- E: 빈도·한글 여부를 맞춰 GLIM component ownership을 shuffle한 quotient memory.

판정 순서는 `B-A` memory 절대 이득 → `B=C` 동형성 감사 → `D-B` GLIM 계층 이득 → `D-E` component 소유권 → 희귀/OOV bucket → 생성 반복/일관성이다. B만 A를 이기면 좋은 n-gram 보조기일 뿐이다. D가 B와 E를 함께 이겨야 GLIM 알고리즘이다.

## 시간순 인과 지도

- **GLIM 1~14:** 복잡한 부품을 제거할수록 살아남아 58비트 입력+MLP+RWKV 골격이 됐다.
- **GLIM 15~33:** 의미 공명·Hebbian·SDM·BPE보다 단순 body/decay가 강했다.
- **GLIM 34~48:** 데이터와 문맥을 키우면 BPC는 내려가지만 Transformer보다 scaling slope가 약했다.
- **GLIM 49~60:** exact ledger는 구조를 완벽히 기억하지만 hidden feedback은 성능을 못 올렸다.
- **GLIM2:** 독립 비트·자모 출력, PTQ, 전부 sign이 죽었다. joint register/QAT 필요조건을 얻었다.
- **GLIM3 1~101:** 이진 몸체는 만들었으나 의미가 부족했다. 짧은 관계 lane과 역할 조립만 소폭 살았다.
- **102~200:** exact 구조 replay는 잇달아 통과했지만 gold/규칙을 빼면 사라졌다.
- **201~337:** CCTC 관계 기질은 얻었으나 147개 판정 중 공식 점수 상승은 6개뿐, 281~337은 0개였다.
- **338~489:** 후보 누출을 제거한 뒤 joint XNOR output과 관측 후속값 attention만 자연 BPC에서 살아남았다.
- **500~621:** 올바른 이진화·반복 수술·successor/exact chunk memory는 보조 이득을 냈고, concept·GLIM거리·텐서 lift·비가환 program은 소유권 대조에서 죽었다.

---
""".splitlines()


def post_600_appendix(records: list[dict[str, Any]]) -> list[str]:
    selected = [r for r in records if r["family"] == "GLIM3" and 601 <= r["number"] <= 621]
    grouped = defaultdict(list)
    for record in selected:
        grouped[record["number"]].append(record)
    manual = {
        601: "next-concept 보조는 최종 A 3.58365, B 3.59255로 실패했다. concept 분류 정확도가 올라가도 LM 확률은 좋아지지 않았다.",
        602: "학습 binary address table은 소유 신호가 없었다. 주소표를 하나 더 만든다고 본체가 그 주소를 읽지는 않았다.",
        603: "causal successor memory는 4천 step에서 약 +0.069 BPC를 냈지만 생성 의미는 여전히 나빴다. 보조 확률 엔진이지 의미 본체는 아니었다.",
        604: "OOV/획 프로브 자체는 살았지만 zero-shot input BPC 이득은 없었다. 구조적 일반화와 LM 이득을 분리했다.",
        605: "held-out ㅋ 계열의 초기 신호가 최종 판정에서 유지되지 않았다.",
        606: "patch memory 이득은 1천 step 약 +0.007로 작고 반복도 나빠졌다.",
        607: "언어학/뇌인지 첫 후보는 실패했다.",
        608: "후보 기전이 자연 BPC 소유권을 못 보였다.",
        609: "후보 기전이 자연 BPC 소유권을 못 보였다.",
        610: "후보 기전이 자연 BPC 소유권을 못 보였다.",
        611: "exact 5-gram GLIM-address memory는 독립 BPC 약 3.47로 통과했다.",
        612: "101+exact memory 혼합은 약 +0.283 BPC라는 큰 보조 이득을 냈다. 다만 token n-gram도 같은 일을 하므로 GLIM 고유성은 미확정이다.",
        613: "target-free familiarity gate가 고정 혼합보다 약 +0.013 BPC 더 나았다. 중재기 방향이 유효했다.",
        614: "6-gram chunk/pass가 약 +0.0166 BPC를 추가했지만 메모리 약 553MB를 썼다.",
        615: "word boundary construction은 약 +0.0066과 860MB로 비용 대비 실패했다.",
        616: "GLIM58 similarity memory는 shuffled와 같았다. exact 주소는 살고 비트 거리는 죽는 법칙을 재확인했다.",
        617: "contextual operator metric은 결정적 자연 성능 판정이 남지 않았다.",
        618: "predictive-equivalence automaton은 random projection 대조를 못 이겼다.",
        619: "legal tensor lift는 rank 구조는 통과했지만 조기 성능 관문에서 대박이 아니었다.",
        620: "successor retrieval engine은 kill됐다.",
        621: "비가환 GLIM program은 B와 shuffled C가 사실상 같아 `KILL_PROGRAM_UNUSED`였다. 프로그램 구조가 성능을 소유하지 않았다.",
    }
    lines = ["# 부록 A — 601~621로 법칙 교차검증", ""]
    for number in range(601, 622):
        lines.append(f"## {number}")
        lines.append("")
        lines.append(manual[number])
        for record in sorted(grouped.get(number, []), key=lambda r: r["suffix"]):
            lines.extend(render_variant(record))
        if not grouped.get(number):
            lines.append("- 직접 파일 증거 없음; 대화 로그/상위 감사 결론만 사용.")
        lines.append("")
    return lines


def current_mainline_appendix(records: list[dict[str, Any]]) -> list[str]:
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record["family"] == "GLIM" and 61 <= record["number"] <= 114:
            grouped[record["number"]].append(record)
    lessons = {
        61: "log-decay 재파라미터화가 50M에서 약 +0.0347 BPC, 3-seed 평균 약 +0.0308을 냈고 5~50 token lane을 약 39.5%로 복구했다.",
        62: "여러 처방을 같은 판에서 비교하자 decay가 일관된 승자였다. substrate 변경보다 시간 조건수리가 먼저였다.",
        63: "희소 기억 배차는 직접 승격 근거를 만들지 못했다.",
        64: "HAWK 대규모판 계열의 실행 파일이다. 후속 65/68 공정 판정을 우선한다.",
        65: "맞춘 예산에서 HAWK를 승격하지 않았다.",
        66: "HAWK 연장판이다. 후속 다중시드 68에서 계열이 닫혔다.",
        67: "지우기·쓰기 분리 기억은 엄격 분모가 부족해 계열 종료됐다.",
        68: "HAWK128 다중시드 확인에서도 수치 수리 없이 닫혔다.",
        69: "사건경계 exact 주소 출력은 구조적으로 통과했다.",
        70: "미학습 역할증거 exact 출력도 통과했다.",
        71: "후보 없이 원문에서 exact 주소를 구성하는 구조판까지 통과했다.",
        72: "자연 사건문으로 옮기자 후보 없는 출력은 실패했다.",
        73: "주소·술어 연결 ledger는 실패했다.",
        74: "동결 LM의 조건부 주소 읽기도 실패했다. 구조 exact 성공이 자연 LM selector로 자동 전이되지 않았다.",
        75: "HGRN1 monotone forget floor는 닫혔다.",
        76: "HGRN1 no-floor도 5-seed에서 닫혔다.",
        77: "4x4 BD-LRU 상태혼합은 승격하지 않았다.",
        78: "GDN2 지우기/쓰기 분리판은 preflight 차단으로 기전 판정이 남지 않았다.",
        79: "AR58 직접판 설계다. 독립 최종 결과가 없으면 승리로 세지 않는다.",
        80: "자기궤적 학습 설계다. 같은 teacher-forced 조건의 최종 판정이 필요하다.",
        81: "RWKV BPTT 128/256 horizon 질문을 열었다. 후속 105의 T128/T256 판이 더 강한 증거다.",
        82: "채널별 decay spectrum 직접판이다. 후속 log-decay mainline이 이 질문을 정식으로 이어받았다.",
        83: "zero-init time-mix output projection 조정판이다.",
        84: "token-shift gated mixer는 전체 BPC 승격으로 이어지지 않았다.",
        85: "RWKV-7 value residual 직접판이다.",
        86: "RWKV-7 matrix memory 직접판이다.",
        87: "GLIM58 local output highway 설계다.",
        88: "train-only GLIM58 auxiliary output teacher 설계다.",
        89: "창 사이 HGRN state passing 후보는 짧은 창 판정 뒤 PARK됐다. T4096 같은 장문맥에서 재판 가치가 남았다.",
        90: "TTT-MLP weight-state 직접판이다.",
        91: "HGRN→HAWK 직렬식은 일반 BPC 신호와 GLIM 소유권/출력 사이 trade-off를 보였다.",
        92: "GLIM-conditioned HGRN/HAWK routing은 구조를 바꿨지만 결정적 승격이 남지 않았다.",
        93: "HGRN→M2RNN matrix-state 경로의 붕괴점을 측정했다.",
        94: "정답 logit의 실제 문맥 소유권을 학습시키는 판이다.",
        95: "동결 M2 body의 dense row-Q3 출력은 직접 실패했다.",
        96: "같은 몸통의 float 출력으로 Q3 세금과 body 한계를 분리했다.",
        97: "모델 자신의 한 글자 오류 뒤 복귀를 학습하는 제한된 출력 수술이다.",
        98: "동결 M2 natural suffix head를 5-seed로 확인하는 판이다.",
        99: "현재 재사용 번호의 T512 판은 T256보다 back BPC를 약 +0.1246 개선했다. 옛 M2RNN 99와 구분한다.",
        100: "packed-Q3 successor memory는 로컬에서 실패해 Colab으로 승격하지 않았다.",
        101: "HGRN 대 RWKV의 sealed 2G equal-token 판이다.",
        102: "GLIM60 H512x6 대 H768x8 스케일 판이다.",
        103: "GLIM58 codebook/rank 계측판이다. rank·형상 측정은 LM 성능과 분리한다.",
        104: "450M에서 direct-w 3.0559 대 log-decay 3.0182, back 약 +0.0349로 통과했다.",
        105: "같은 본체에서 T256이 T128보다 back 약 +0.1300 좋아 장문맥 방향을 확정했다.",
        106: "10/30/90M direct-w/log-s 초기 scaling 계기판이다. 최종 기울기 판단은 107을 우선한다.",
        107: "T512 B의 50/100/200M 기울기는 doubling당 약 -0.115로, 요구 -0.137과 Transformer 약 -0.196에 못 미쳐 실패했다.",
        108: "미등록 음절 CLAIM 판은 lookup 2.97, GLIM 4.14, shuffle 5.12로 실패했다. open-vocab 장점이 이 판에서는 성능으로 현금화되지 않았다.",
        109: "HAWK는 B보다 약 +0.0034 BPC만 좋아 +0.010 게이트를 못 넘어 실패했다.",
        110: "승자 시간축에 계기판을 붙이는 도구판이다.",
        111: "HGRN은 50M 절편에서 B 3.4090→3.3547, 약 +0.0543으로 통과했다.",
        112: "HGRN 기울기는 약 -0.102로 B의 -0.115보다도 약해 실패했다. 절편 승리와 scaling 승리를 분리했다.",
        113: "xLSTM은 50M에서 B 3.4090→3.3229, 약 +0.0860으로 통과했다.",
        114: "xLSTM T512의 50/100/200M 기울기 판이다. 현재 저장 문서상 결과 대기이므로 결론을 미리 쓰지 않는다.",
    }
    lines = ["# 부록 B — 현재 GLIM mainline 61~114 교차검증", ""]
    for number in range(61, 115):
        variants = sorted(grouped.get(number, []), key=lambda r: r["suffix"])
        title = "; ".join(title_for(r) for r in variants[:3]) if variants else "직접 파일 없음"
        evidence = evidence_paths(variants[0], limit=2) if variants else "없음"
        lines.append(f"- **GLIM {number}** — {title}")
        lines.append(f"  - 귀납: {lessons[number]}")
        lines.append(f"  - 근거: {evidence}")
    lines += [
        "",
        "이 교차검증이 GLIM-AREM에 주는 제약은 명확하다. **log-decay와 긴 창은 본체를 개선하지만 scaling slope를 아직 못 고쳤다.** 그러므로 exact residual memory는 절편용 양념으로만 끝나면 실패고, 100/200/400M에서 기울기까지 바꾸는지 봐야 한다.",
        "",
    ]
    return lines


def main() -> None:
    payload = json.loads(INDEX.read_text(encoding="utf-8"))
    records = payload["records"]
    glim3 = [r for r in records if r["family"] == "GLIM3" and 1 <= r["number"] <= 600]
    by_number: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for record in glim3:
        by_number[record["number"]].append(record)
    used_numbers = len(by_number)

    lines = header(
        payload["record_count"],
        payload["historical_deleted_evidence_count"],
        used_numbers,
        len(glim3),
    )
    lines += original_glim_ledger(records)
    lines += glim2_ledger(records)
    lines += ["# GLIM3 001~600 전수 장부", ""]

    current_phase = None
    for number in range(1, 601):
        phase = phase_for(number)
        if phase != current_phase:
            current_phase = phase
            lines += [f"# 구간 — {number:03d}: {phase}", ""]
        lines += [f"## {number:03d}", ""]
        variants = sorted(by_number.get(number, []), key=lambda r: (r["suffix"] != "", r["suffix"]))
        if not variants:
            lines += [
                "- **번호 미사용/직접 증거 없음.** 실험을 억지로 채워 넣지 않는다.",
                "- 귀납: 이 번호 자체에서는 결론을 만들 수 없다.",
                "",
            ]
            continue
        for record in variants:
            lines.extend(render_variant(record))
        lines.append("")

    lines += post_600_appendix(records)
    lines += current_mainline_appendix(records)
    lines += [
        "# 부록 C — 재현 인덱스", "",
        "이 문서는 `_glim_experiment_evidence_index.json`에서 렌더링했다. 인덱스는 현재 작업트리와 `git 0446671^`의 삭제 전 판정 문서를 SHA-256과 함께 묶는다. 재생성 순서:", "",
        "```powershell", "python _build_glim_experiment_evidence_index.py", "python _write_glim_001_600_inductive_audit.py", "```", "",
        "# 최종 결론", "",
        "GLIM에서 살아남은 것은 **모양의 의미거리**가 아니라 **조립식 exact 주소**, **로그 시간척도**, **joint 출력**, **관측 후속값**, **외부 잔차 중재**다. 따라서 다음 엔진은 비트끼리 의미를 추측하게 만드는 장치가 아니라, 넓은 문맥 본체가 틀린 사건을 GLIM 주소가 정확히 기억하고 마지막 확률에서만 갚는 장치여야 한다.", "",
        "이 결론을 뒤집을 조건도 분명하다. full GLIM exact memory는 token-ID exact memory와 같아야 한다. GLIM-AREM의 C/J/T quotient 팔이 그 둘과 component-shuffle을 희귀/OOV heldout에서 함께 못 이기면, 남은 것은 좋은 memory 보조기뿐이고 GLIM 고유 발명은 아니다. 그 경우 GLIM의 확실한 가치는 open vocabulary·무테이블·정확 구조 주소·실행비용으로 한정하고, BPC 1.5의 본체는 별도의 scaling engine에서 찾아야 한다.", "",
    ]

    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {OUTPUT.name}")
    print(f"lines={len(lines):,} bytes={OUTPUT.stat().st_size:,} used_numbers={used_numbers}")


if __name__ == "__main__":
    main()
