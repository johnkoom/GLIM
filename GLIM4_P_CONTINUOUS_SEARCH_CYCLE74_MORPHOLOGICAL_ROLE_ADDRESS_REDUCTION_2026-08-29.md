# GLIM4-P 연속 이론탐색 74차 — 형태주소 회로와 장부비용 분리

작성일: 2026-08-29  
상태: `MORPHOLOGY_CHEAPENS_LOCAL_ADDRESS__DOES_NOT_BIND_PREDICATE_SCOPE`

```text
CODE = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
READY_FOR_APPROVAL = NONE_IN_CYCLE_74
```

## 판정

```text
"비벡터면 장부가 커질 수밖에 있다"                 = 틀림
"임의 관계를 exact 보존하면 총 기억정보가 커진다"   = 맞음
"큰 장부를 허용하면 학습 파라미터는 크게 줄일 수 있다" = 맞음
"글림비트가 그 장부의 주소·조회까지 해결했다"       = 미확인
```

비용은 `Theta`(고정 학습 파라미터), `D`(영구 corpus 장부), `W(T)`(문맥 임시 장부)로
분리해야 한다. 작은 GLIM 실행규칙과 큰 `W(T)`의 조합은 공학적으로 가능하다. 그러나 공정한
비교비용은 `|Theta| + |D| + peak W(T)`와 조회시간이며, `Theta`만 세면 정보비용을 장부 뒤에
숨기게 된다.

## 이번 후보

한글 종성 bit와 조사 이형태를 작은 회로로 읽어 명사구의 역할주소를 만들고, 표면 굴절형은
무벡터 형태 transducer로 정규화한 뒤 exact 비국소 장부에 기록한다.

- State: 정규화된 명사 후보와 occurrence별 exact 관계행
- Write: 조사·어미 회로가 제안한 역할주소에 occurrence를 기록
- Compose: 문맥 장부의 행을 이어 붙이고 동일 정규형을 합침
- Read: 현재 술어 query와 맞는 역할행을 exact 조회
- Credit: 실제 사용된 행에만 next-choice loss를 귀속
- LegalOutput: GLIM-C의 legal choice branch만 출력

## 비동형 감사

GLIM의 canonical 종성 field는 받침 유무 같은 국소 형태조건을 공유 회로로 계산할 수 있다.
임의 TOKEN permutation은 최악의 경우 문자별 lookup이 필요하므로, 이 부분에는 GLIM 고유의
파라미터·표본 공유 가능성이 있다.

그러나 이것은 **역할후보 검출기**만 싸게 만든다. 같은 `이/가`, `을/를`도 종속절·보문·명사화
안에서 서로 다른 술어에 속한다. 어느 술어가 그 주소를 지배하는지 결정하지 못하면 Write와
Read가 연결되지 않는다. 이를 stack/parser로 보충하면 이미 실패한 GAST·role-stack 계열이며,
모든 후보를 occurrence별로 보존하면 exact 장부 계열이다.

형태 FST로 표면형을 어간에 합치는 것도 장부 중복을 줄이는 GLIM-C 전처리다. raw next-loss에서
비국소 지배관계를 자가생성하는 새 상태 불변량은 아니다.

## 기존 자연자료 대조

- `glim3_102_local_results.json`: `SUBJECT_OBJECT_BINDING_FAIL`
- `glim3_116b_natural_unseen_event_binding_results.json`: `NATURAL_UNSEEN_EVENT_BINDING_FAIL`
- `glim3_118a_write_audit_results.json`: `118A_PREDICATE_FIRST_WRITE_FAIL__STOP_BEFORE_READ`
- `glim3_120_role_purity_no_go_results.json`: recurrence role family 종료
- `glim3_154_exact_suffix_role_candidate_ledger_results.json`: suffix candidate filter 실패
- `GLIM4_01_PARALLEL_ROLE_TAPES_1M.json`: role tape 탈락
- `GLIM4_02_GAST_NATURAL_SCOPE_RESULT_2026-08-27.json`: natural scope 대형신호 없음

형태계열도 같은 경계를 보였다.

- morpheme seam-flow의 고유 seam gain: `-0.000998 BPC`
- persistent morphology의 local 대비 connection gain: `-0.078558 BPC`
- causal morphological echo의 canonical fallback gain: `+0.004320 BPC`
- causal morphological echo의 TRUE 고유 margin: SHUFFLE `+0.005760`, TOKEN `+0.003894 BPC`

마지막 양성은 작고 사전관문보다 낮다. 즉 GLIM 형태구조가 국소 공유와 장부 중복에는 도움을
주지만 자연 비국소 주소/query를 만들었다는 증거는 아니다.

## 새 경계

`BLOCKED_REPEAT__MORPHOLOGY_NORMALIZER_PLUS_EXACT_LEDGER`

다음 후보는 조사·접사·lemmatization을 더 추가해서는 안 된다. raw next-loss만으로 **어느 술어가
어느 명사구를 지배하는지** 선택하는 self-supervised scope 연산이 있어야 하며, parser/stack,
full-token equality, suffix lookup, dense hidden 없이 canonical GLIM이 matched SHUFFLE/TOKEN보다
비국소 증분 `>=0.03 BPC`일 사전근거를 제시해야 한다.

## 결론

큰 장부를 허용해 파라미터를 획기적으로 줄이는 방향은 유효하다. 이번 형태주소 방식은 그
파라미터 공유의 한 조각은 설명하지만, 현재 GOAL의 병목인 address/query birth를 해결하지 못했다.

`NO_NEW_HYPOTHESIS_IN_CYCLE_74__ACTIVE_SEARCH_CONTINUES`.
