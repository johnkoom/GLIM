# GLIM4-02 미관측 입력 기회질량 스케일링 단일 감사 계약

작성일: 2026-08-27  
상태: `SEALED_BEFORE_DATA_READ`

## 질문 하나

GLIM이 실제로 소유한 미관측 한글 입력 조립 이득이 100M 규모에서도 전체 언어성능과
스케일 기울기를 바꿀 만큼 자주 발생하는가?

## 고정 자료와 분할

- corpus: `D:\COPURS_말뭉치\korean_corpus.txt`
- UTF-8, decode error ignore
- train prefix: `1M / 10M / 40M / 100M` Unicode characters
- 각 평가: 해당 prefix 바로 다음 `2,000,000` characters
- 한글 음절: `U+AC00..U+D7A3`
- 외부 사전·형태분석기·validation 기반 선택 없음

각 규모에서 train prefix에 한 번도 없던 한글 음절의 평가 token 질량과 type 수를 센다.
전체 문자당 기회질량 `m`에 대해, 그 사건에서 uniform 11,172-way fallback을 완벽예측으로
바꾼다는 낙관적 proxy를 다음처럼 둔다.

```text
optimistic_uniform_proxy_BPC = m * log2(11172)
```

이 값은 실제 모델 이득 보장이 아니라 OOV exact-identity 슬롯의 낙관적 적용량이다.
Unicode byte 모델도 새 음절을 표현할 수 있으므로 이 감사 통과만으로 GLIM 소유권을
주장하지 않는다.

## 사전 봉인문

100M에서 다음을 모두 만족할 때만 open-world 입력을 주력 스케일 후보로 유지한다.

```text
OOV Hangul token mass over all characters >= 0.00372
unseen Hangul types >= 32
optimistic_uniform_proxy_BPC >= 0.05
100M proxy / 10M proxy >= 0.50
```

하나라도 실패하면 다음을 닫는다.

```text
미관측 입력 조립만으로 Transformer 대비 전체 BPC·데이터 기울기를 뒤집는 경로
```

648/667의 국소 OOV 능력 자체는 폐기하지 않는다. threshold·window·train size를 바꿔
재시험하지 않으며, 결과 뒤 전체 역사와 기본가설을 다시 감사한다.

