# 순서 합성 후보의 자연 개발 실행기 준비

상태: IMPLEMENTED_PHASE_PIPELINE_WITH_OFFLINE_COMPONENT_CHECKS_NOT_READY.

기존 candidate·integration 준비 폴더는 수정하지 않았다. 이 폴더에는 실제 후보 선택·원문 부모·출력 통계 함수에 연결된 네 단계 실행기 소스가 있다. 자연어 실행은0회다. AUTHORIZATION·LOCK·자연 실행 CONTRACT는 아직 없다. run.py 첫 동작은 새 권한과 계약·소스 잠금을 확인하는 것이므로 현재 자연 실행은 허용되지 않는다.

## 목표와 새 관측

GLIM 비트가 흐를 때 만들어지는 짧은 어절 함수를 공유하면, 전체 어절 주소가 다른 곳에도 같은 예측 작용을 적용할 수 있는지가 질문이다. 기대 LM 이점은 공유에 따른 예측 전이와 저장·조회 감소다. 비트의 물리적 연산 이득과 Transformer 우위는 별도 전체 비용·동일 조건 실험이 필요하다.

앞선 재귀 전이는144첫 수정 모두 미채택이었다. 현재 flat 선택은 글자 비트 기록·어절 경계 보존·두 어절 합성·C출력을 완성된 묶음으로 평가한다. OR/첫끝 글자/길이 홀짝은 주후보가 아닌 강한 대조다. 이 함수는 마지막 상수 resetter와 이후 NOT 홀짝으로 환원된다. 일반적인 어절 내부 순서나 의미를 보존한다는 주장은 하지 않는다.

작은 독립 검산은 COMPONENT_CONTRACT.md를 고정하고1회 실행했다. 함수16조합·결합법칙64조합·길이0~5 reset/suffix동치1365개·126좌표 mixture NLL finite difference를 통과했다. 최대 기울기오차2.2822502741826067e-10, zero-head오차3.469446951953614e-18, abstract C19 Han mass오차0이다. 정상 lifecycle와6개 잘못된 개방·통계출처·freeze변조 조건도 검사했다.

검산 전체0.4313980999868363초, child내부0.1844169999822043초, parent+child sampled working set48123904bytes,0.05초 샘플이다. 자연어·optimizer fit·corpus parse·parent parameter parse는0이었다. CPU10초/전체15초/128MiB 한도 안에서 완료했다. 메모리는 샘플 최댓값이며 순간 peak를 보장하지 않는다. 모든 수치는 이 abstract 부품 검산 범위다.

검산 뒤 run.py에는 동결 artifact 재로딩과 preliminary도 complete를 요구하는 조건을 추가했다. component검산은 run.py를 import하지 않았다. 당시 run소스의 정확한 bytehash를 run_at_component_check.txt에 보존했다. 실제 검사한 core/출력/guard/provenance소스는 변경하지 않았다. 실행기 전체 런타임을 검증했다는 뜻이 아니다.

## 실제 단계 연결

| 단계 | 형성할 텍스트 | 학습 통계 | 고정 부모 | 다음 경계 |
|---|---|---|---|---|
| PROP | 등록6문서 | PROP만 fit | 각 문서 제외 B128 parent | descriptors·heads·counts·출처 freeze |
| CONF | 등록7문서 | 동결 PROP통계 | B119 PROP parent | 채택 판단 freeze |
| A | PROP+CONF13문서 | 출력 통계·head만 refit | B114 full-A parent | descriptors 고정·model/counts freeze |
| B | 기존13개 개발문서 | 동결 A통계 | B114 full-A parent | 원문 점수·독립 감사 |

CONF/B 단계에는 inherited-count fit함수가 들어갈 수 없다. fit 문서와 score 문서의 정확한 ID집합을 강제한다. 작은 subset으로 통과시키지 않는다. pool/source/words는 복사한 read-only array와 hash·shape·dtype·metadata·base scalar 출처를 보관한다. phase가 바뀔 때 freeze파일을 검증한다. 정수 count의 실제 학습 오류나 임의 코드 변조를 방어하는 보안 장치는 아니다.

CONF 문서 텍스트는 proposal freeze 뒤에, A통계 refit은 confirmation freeze 뒤에, B 텍스트/features는 model freeze 뒤에 형성한다. 잠금 artifact를 다시 읽어 후보·판단·모델을 복원한다. 원래 NPZ 컨테이너에는 A/B bytes가 함께 있으므로 Bbytes를 전혀 읽지 않았다는 표현은 쓰지 않는다.

B는 이미 여러 번 노출된 개발자료다. 단계② 마지막 조건인 미노출 단어군·문서 재현이나 독립 final test가 아니다. 이 runner가 완료돼도 단계②를100%로 올리지 않는다.

## 후보와 대조의 고정 상한

TRUE/JAMO/SHUFFLE 각각 입력-only balance shortlist 최대12bits, ordered pair최대132개다. 주후보 ORDERED_COMPOSE는 기존 flat penalty·support gate를 적용한다. 대조6종은 ORDERED_SOURCE/CONTEXT/PAIR와 LAST/OR/XOR_COMPOSE이며 같은 shortlist에서 raw document-excluded-count credit최솟값을 고른다. 대조에는 주후보의 penalty·occupied-support gate를 적용하지 않아 일부러 더 유리한 선택을 준다. 이 비대칭과 전체 비용을 보고해야 한다.

길이 홀짝은 projection4개별 단일 후보이며 bit주소·탐색 penalty는0이다. count후보 최대2784개다. 같은 유효 한글 어절 집단의 VALID_CONST와 넓은 집단의 기존 ROOT를 분리한다. primary의 CONF 채택은 두 기준의 문서별 최소 손실 대비 전체0.002BPC 이상·description+search벌점보다 큰 raw bit이득·7문서중4문서이상 양성(>1e-8bit)이다. 문서별 oracle baseline이므로 더 보수적인 채택 기준이다.

ADDITIVE는 primary와 독립 선택된 두 단일 어절 대조의 pair descriptor union최대3개를 사용한다. descriptor당 PROP문서제외6head+fullPROP1head, 이후A1head로 총최대72head fits다. ADDITIVE의 모든132pairs를 독립 탐색하는 계약은 아니다. 같은 선택 descriptor의 상호작용 판별과 추가 두 marginal descriptor 대조에만 해당하며 전체 additive 가설 계열을 이겼다고 주장하지 않는다.

최적화의 success·목적함수 비악화·projected-gradient<=1e-5 nats를 모두 확인한다. 한 fold라도 미완료이면 positive interaction판정은 차단한다. run.py의 결과는 항상 독립 감사 대기이며 quality_gate·structure_gate·interaction_claim_allowed는false다. 실제 최종 판정은 아직 없는 independent audit가 해야 한다. 부품 gradient검사는 optimizer의 실제 수렴·자연문서 연결·전역최적해를 검증하지 않는다.

## 남은 실행 조건

코덱·C19 vector/scalar·실제 부품 raw replay·11172한글/비한글/EOS 분포·count Credit·collapse/source-constant 작용 집단의 독립 감사를 완성해야 한다. 새로운 total wall/memory/output/search 계약과 natural watchdog가 필요하다. 현재 숫자2784/72는 소스의 탐색 상한이며 실행 시간·메모리 한도나 허가가 아니다.

같은 학습 corpus에서 빈도표·모델 선택을 검산한 것을 독립 OOF로 표현하지 않는다. 새 미노출 입력 검사는 별도 승인된 출처와 freeze가 있어야 한다. 자연 실행 전 새 정확한 계약·LOCK·사용자 허가가 필요하며 이전 재귀 전이 실행 허가는 소비됐다.

다음 판단은 후보를 변경하는 것이 아니라 현재 구현의 실제 원문 감사·collapse 진단·watchdog 계약을 완성하는 것이다. ①100%(4/4),②83%(5/6),③~⑥0%·대기다. 전 과정 목표는 계속 active다.
