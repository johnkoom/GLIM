# GLIM4-P 연속탐색 Cycle 131 — HBR-CL 실행 완결 사전등록

작성일: 2026-08-30  
후보: `GLIM4-P/HBR-CL` (`Hierarchical Bit Relation — Conditional Likelihood`)  
초기 판정: `READY_FOR_APPROVAL__HBR_CL_ENVIRONMENT_SMOKE_ONLY`  
후속 정정: `WITHDRAWN_BY_CYCLE132__COMPOSE_WAS_REFIT_NOT_STATE_COMPOSITION`

> 2026-08-30 자기감사에서 `Compose=raw graph union 뒤 global refit`은 배포 예측상태의
> 합성이 아니라 훈련 장부 재학습임이 확인됐다. 이 문서의 실행권은 철회한다. 후보를 버리거나
> 결과 뒤 수리한 것이 아니라, 코드·설치 전 Cycle 132에서 build state와 bounded online state를
> 분리해 형식계약을 다시 잠갔다.

```text
ALGORITHM_CONTRACT = SUPERSEDED_BY_CYCLE132
CODE = NOT_WRITTEN
SYSTEM_INSTALL = NOT_RUN
TRAINING = NOT_RUN
GPU = NOT_RUN
HBR_NATURAL_RESULT = UNTESTED
NEXT_AUTHORITY = NONE_FROM_THIS_DOCUMENT
```

Cycle 129의 핵심 가설은 유지한다. 다만 그 문서의 모호한 `posterior link likelihood`를 고정 MDL
partition 아래의 **조건부 microcanonical plug-in likelihood**로 좁힌다. 이는 posterior 평균이라는
주장이 아니다. Cycle 130에서 발견한 query block, 계산량, node type, bit accounting, `<unk>` 경계의
빈칸을 아래처럼 코드 전에 닫는다.

## 1. 고정 주장과 귀속

```text
H1:
  canonical GLIM58 FORM이 WORD의 shared block partition을 바꾸고,
  그 partition으로 압축한 prefix CONTEXT likelihood가 local base의 nonlocal BPC를 줄이며,
  capacity-matched SHUFFLE/TOKEN보다 각각 0.03 BPC 이상 낫다.

H0:
  CONTEXT가 predictive partition을 전부 소유해 FORM은 spelling rail에 머물거나,
  canonical GLIM의 기여가 control과 구별되지 않는다.
```

- `generic`: nested degree-corrected layered SBM, microcanonical likelihood, MDL partition.
- `GLIM-owned`: 한글 음절을 tokenizer/embedding 없이 canonical 58 signed literals로 바로 쓰는 FORM,
  executable GLIM legal trie로 다음 bit를 읽는 출력, TRUE/SHUFFLE/TOKEN 인과 분리.
- 이 실험은 Transformer 승리 주장이 아니라 GLIM-owned 비국소 증분의 첫 반증 시험이다.

## 2. frozen data와 경계

원천은 `GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz` 하나다. 분할은 문자열 복원 뒤가 아니라
**cache token index에서 먼저** 한다.

```text
fit:         train[0:700_000]
calibration: train[700_000:1_000_000]
evaluation:  val[0:200_000]
```

- vocabulary는 1,817개다. ID 0의 `<unk>`는 길이 5 문자열이 아니라 한 개 atomic special token이다.
- whitespace ID는 `1='\n'`, `2=' '` 두 개다. 이 둘 사이의 nonempty token-ID tuple이 exact word다.
- 연속 whitespace는 빈 word를 만들지 않는다. 구두점과 `<unk>`는 word 내부 token이 될 수 있다.
- BPC 분모와 split 경계는 복원 문자열 길이가 아니라 cache position 수다.
- calibration과 evaluation은 각각 query state를 빈 상태로 reset하며 서로 Write를 공유하지 않는다.

fit 700K에서 이미 read-only로 센 고정 규모:

```text
closed word tokens              167,710
exact word types                 53,590
64-word context segments          2,621
CONTEXT multiplicity            167,710
CONTEXT condensed edges         155,180
FORM multiplicity            11,658,928
FORM condensed edges          4,189,916
used signed literal nodes           111
estimated total nodes            56,322
estimated condensed edges      4,345,096
```

## 3. 고정 graph와 세 arm

undirected weighted multigraph의 node type은 `WORD`, `SEGMENT`, `LITERAL`이다. bottom partition에는
type ID를 `pclabel`로 넣어 서로 다른 type이 같은 block에 들어가지 못하게 한다.

```text
FORM layer:
  WORD -- signed literal
  현대 한글 완성형 token마다 glim_encoder.encode_syllable()의 canonical 58자리만 사용.
  multiplicity를 보존한 condensed edge weight 사용.

CONTEXT layer:
  SEGMENT -- WORD
  공백으로 닫힌 word 64개마다 segment 하나.
  마지막 segment가 16 word 미만이면 fit graph에서 제외.
```

세 arm은 WORD identity, CONTEXT graph, edge 수, code 길이, signed-literal alphabet을 공유한다.

```text
TRUE:    canonical GLIM58.
SHUFFLE: seed 4_129_001로 fit 전에 character-to-valid-GLIM58 대응을 전역 permutation.
TOKEN:   같은 seed, 같은 58자리 alphabet에서 character마다 고정 injective random code.
```

non-Hangul token에는 어느 arm도 FORM edge를 만들지 않는다. control code는 FORM에만 쓰며 local base와
legal output은 항상 canonical executable GLIM이다. BPE, dense vector, 형태소/POS/사전, pretrained model,
NEXT/follower/suffix edge는 금지한다.

## 4. 고정 fit

각 arm에 seed 정수 `4_129_001`을 재설정하고 다음 한 번만 fit한다.

```python
gt.seed_rng(4_129_001)
state = gt.minimize_nested_blockmodel_dl(
    g,
    base_state=gt.LayeredBlockState,
    base_state_args=dict(
        ec=edge_layer,
        eweight=edge_multiplicity,
        pclabel=node_type,
        independent=True,
        deg_corr=True,
    ),
    simple_init=False,
    refine=True,
    epsilon=0.001,
)
```

- `independent=True`는 FORM/CONTEXT의 edge count model을 분리하지만 node의 bottom partition은 공유한다.
- MDL 최소 point partition 하나만 쓴다. posterior MCMC, posterior average, arm별 iteration/block 수 조정은 없다.
- 실제 thread 수와 graph-tool/OpenMP build를 기록한다. 같은 host/container/thread 수를 세 arm에 고정한다.
- optimizer가 같은 seed에서도 다른 partition을 내면 재시도하지 않고 `BLOCKED_OPTIMIZER_NONDETERMINISM`이다.

## 5. 완결된 Read 법칙

아래 count는 fitted bottom `CONTEXT` layer만 뜻한다.

```text
r: segment bottom block
s: word bottom block
e_rs: fitted CONTEXT block-pair multiplicity
e_r, e_s: fitted CONTEXT half-edge totals
n_r: fitted segment nodes in r
k_w: fitted CONTEXT degree of known word w

a_w(h): current query segment prefix에서 known word w가 나온 횟수
c_s(h): sum_{b(w)=s} a_w(h)
m(h):   sum_w a_w(h)
```

### 5.1 query segment block

현재 prefix `h`를 어느 fitted segment block에 둘지 empirical prior `n_r/N_segment`와 fixed-partition
microcanonical likelihood로 한 번에 정한다.

```text
L_r(h) = log(n_r / N_segment)
       + sum_s [lgamma(e_rs + c_s + 1) - lgamma(e_rs + 1)]
       -       [lgamma(e_r  + m   + 1) - lgamma(e_r  + 1)]

r*(h) = argmax_r L_r(h)
```

`m=0`이면 HBR은 사용하지 않고 local base로 fallback한다. 동률은 block의 fitted segment global-ID
정렬 tuple을 사전순 비교해 가장 작은 block으로 고정한다.

### 5.2 다음 known word likelihood

고정 partition에서 CONTEXT edge `(query_segment,w)` 하나를 더했을 때의 undirected
degree-corrected microcanonical likelihood ratio는 다음이다.

```text
u(w|h) = ((e_{r*s}+c_s+1)(m+1)(k_w+a_w+1))
         / ((e_{r*}+m+1)(e_s+c_s+1)(a_w+1))

q(w|h) = u(w|h) / sum_{known v} u(v|h)
```

이는 `dl=False`인 edge likelihood의 plug-in ratio다. fitted partition을 다시 움직이지 않고 upper-level
DL을 candidate마다 호출하지 않는다.

### 5.3 전수 word 호출 제거

known word의 executable bit string으로 prefix trie를 만들고 다음을 미리 합산한다.

```text
T[node,s] = sum_{w below node, b(w)=s} (k_w+1)
delta_w   = (k_w+a_w+1)/(a_w+1) - (k_w+1)
F_s       = ((e_{r*s}+c_s+1)(m+1)) / ((e_{r*}+m+1)(e_s+c_s+1))

M(node|h) = sum_s F_s *
            (T[node,s] + sum_{repeated w below node,b(w)=s} delta_w)
```

따라서 bit branch mass는 두 child의 sparse block sum과 현재 segment에서 반복된 최대 64개 word 보정만으로
정확히 계산한다. Cycle 130의 `15,564,786,780` candidate 호출은 금지한다. trie sparse pair 수, peak
read latency, total read time을 보고하며, toy smoke에서 이 항등식이 전수합과 맞지 않으면 실행하지 않는다.

## 6. causal Write와 OOV

1. target bit/token을 먼저 예측한다.
2. whitespace가 관측되어 word가 닫힌 뒤에만 Write한다.
3. fit-known exact token-ID tuple이면 `a_w`, `c_s`, `m`을 증가시킨다.
4. OOV word는 block을 임의 생성하지 않고 HBR context Write에서 무시한다. local base는 그대로 관측한다.
5. actual nonempty word 64개가 닫히면 query segment를 reset한다. OOV도 이 64개 경계에는 포함한다.

`last-4` 진단 branch는 같은 current segment에서 마지막 4개 fit-known word만으로 `a,c,m,r*`를 다시
계산한다. 미래 word, calibration 이후 state, validation edge는 fit partition에 들어가지 않는다.

## 7. canonical legal output

공통 local base는 fit 700K canonical token IDs로 다시 세운 기존 GLIM order64→order20→global
Jeffreys `0.5` count-backoff, LCC exact compaction, GLIM3-712/713/714 legal projection이다.

- HBR trie는 1,817-token executable codeword를 이어 붙인 known-word bit string과 terminal `END`를 쓴다.
- 현재 word bit-prefix와 맞는 candidate subtree가 없으면 그 word가 닫힐 때까지 HBR을 끄고 base로 fallback한다.
- `END` mass는 whitespace ID 1과 2의 local-base codeword probability 비율로만 나눈다.
- 매 legal bit decision에서 HBR 두 child mass를 합 1로 정규화한다.
- 최종 bit 확률은 `p_mix=(1-lambda)p_base+lambda*p_HBR`이다. HBR unavailable이면 `p_base`다.
- `lambda`는 arm별로 `{0,1/8,1/4,1/2}` 중 calibration 300K 총 next-bit NLL 최소, 동률은 작은 값이다.

legal branch mass error가 한 번이라도 `1e-12`를 넘거나 target을 Write 전에 참조하면 즉시 실패다.

## 8. 여섯 메커니즘

| 항목 | 고정 계약 |
|---|---|
| State | raw executable word trie, fixed layered MDL hierarchy, bottom CONTEXT sufficient counts, local-base counts, current causal `a,c,m` |
| Write | whitespace 뒤 fit-known word count만 증가; 64 actual words에서 reset |
| Compose | 두 training shard의 raw weighted graph를 union한 뒤 objective를 전역 refit; block label concat 금지 |
| Read | `L_r`, `u`, sparse trie mass `M`만 사용 |
| Credit | cache-position next-bit NLL/BPC, paired block CI, graph/model coded bits |
| LegalOutput | canonical prefix-free grammar의 두 branch mass와 base/HBR bit mixture |

## 9. exact compression comparator

관계 rail의 explicit observed ledger 기준은 fitted CONTEXT token edge list다.

```text
L_ledger = E_context * (ceil(log2 N_segment) + ceil(log2 N_word))
         = 167,710 * (12 + 16)
         = 4,695,880 bits
```

모든 정수 array는 다음 self-delimiting fixed-width code로 센다.

```text
gamma(n) = 2*floor(log2 n)+1, n>=1
fw(A,U)  = gamma(len(A)+1) + gamma(U+1) + len(A)*ceil(log2 U)
           # A value domain: 0..U-1
```

`L_relation`에는 아래를 빠짐없이 더한다.

1. bottom WORD/SEGMENT/LITERAL block-ID arrays.
2. 모든 upper hierarchy `bs` arrays.
3. sparse CONTEXT bottom block matrix의 `(r,s,count)` arrays와 entry 수.
4. WORD CONTEXT degree vector `k_w`.
5. segment-block size vector와 canonical tie-break member ordering.
6. selected lambda와 필요한 dimension/header gamma codes.

`e_r,e_s,T`와 trie sparse cache는 위 state와 executable word dictionary에서 재생성되므로 coded state에는
중복 계상하지 않되 실제 RAM에는 계상한다. raw word dictionary/FORM edge list/local base는 relation ledger와
공통 또는 form rail이므로 `L_relation` 비교에서 제외하고 각각 별도 bits/RAM을 보고한다.

통과 조건은 오직 `L_relation < 4,695,880`이다. graph-tool의 nat 단위 model DL은 참고값으로 별도 보고하며
위 operational state bit 수를 대신하지 못한다.

## 10. 코드 전 toy 항등식·환경 관문

다음 한 단계만 새 승인 대상으로 삼는다. 자연 1M 실행 승인이 아니다.

1. Windows에 없는 `graph_tool`을 위해 official `tiagopeixoto/graph-tool:release-3.1` container만 쓴다.
2. pull 뒤 실제 immutable RepoDigest를 기록하며 tag만으로 결과를 확정하지 않는다.
3. network off, GPU off, memory `2g`, CPU-only toy graph에서만 실행한다.
4. WORD/SEGMENT/LITERAL type constraint와 FORM/CONTEXT layer 분리가 실제 state에 보존되는지 확인한다.
5. 100개 고정 random prefix/edge에서 closed-form `-log u` 차와
   `modify_edge_dS(..., entropy_args={'dl': False})` 차의 최대 절대오차가 `1e-10` 이하여야 한다.
6. 모든 toy trie node에서 sparse `M`과 word 전수 `sum u` 상대오차가 `1e-12` 이하여야 한다.
7. toy legal output의 branch mass error가 `1e-12` 이하여야 한다.

하나라도 실패하면 각각 `BLOCKED_SCORE_FORMULA_MISMATCH`, `BLOCKED_READ_AGGREGATION`,
`BLOCKED_LEGAL_OUTPUT`으로 닫고 1M 코드/실행으로 넘어가지 않는다.

## 11. 자연 1M 성공 관문 — toy 통과 뒤 별도 승인 필요

Cycle 129의 threshold는 바꾸지 않는다.

```text
mechanism:
  every target predicted before Write
  legal mass error <= 1e-12
  no validation edge in fitted partition
  no dense embedding / pretrained feature

nonlocal mass:
  |p_HBR_full(1)-p_HBR_last4(1)| > 1e-6 인 evaluation bit decisions >= 5%

prediction:
  BPC_base - BPC_TRUE >= 0.05
  BPC_SHUFFLE - BPC_TRUE >= 0.03
  BPC_TOKEN   - BPC_TRUE >= 0.03
```

CI는 evaluation cache positions를 순서대로 4,096개씩 자른 paired contiguous blocks에서 10,000회
bootstrap한다(seed `4_129_001`, 마지막 짧은 block 포함). 두 control margin의 percentile 95% CI lower가
모두 0보다 커야 한다.

추가 통과 조건:

- `L_relation < 4,695,880 bits`.
- 세 arm 전체 hard wall `7,200s`, container peak RSS `16 GiB` 이내.
- toy 대비 Read formula나 optimizer 설정 변경 없음.

## 12. 실패 봉인

```text
TRUE가 두 control을 못 이김:       GENERIC_BLOCK_LM_ONLY__NO_GLIM_OWNERSHIP
nonlocal mass < 5%:                BLOCK_TOPIC_PRIOR_TOO_NARROW_FOR_GENERAL_GLIM_P
TRUE gain < 0.05 또는 CI 실패:     FORM_TO_SEMANTIC_BLOCK_BRIDGE_FAIL
L_relation >= ledger:              BLOCK_COMPRESSION_ASSUMPTION_FAIL
7,200s/RSS 계약 실패:              BLOCK_HBR_1M_ENGINEERING_BUDGET_FAIL
```

실패 뒤 segment 32/128, FORM n-gram, block 수, seed, lambda grid, NEXT layer, posterior MCMC, POS/형태소,
Docker 자원량을 바꿔 재실행하지 않는다. 1M을 통과해도 10M/50M/GPU/Transformer 대조는 새 승인 전까지
금지한다.

## 13. 승인 preview

현재 host에는 `docker`, `conda`, `mamba`, `pixi`, `winget`이 없고 WSL `2.6.3.0`만 확인됐다.
official graph-tool은 native Windows 대신 WSL 또는 official Docker image를 안내한다. 따라서 다음 승인은
아래 system change와 toy smoke만 정확히 허용해야 한다.

```text
A. Docker Desktop 4.88.1 Windows x86_64 installer를 official URL에서 workspace staging으로 다운로드.
   https://desktop.docker.com/win/main/amd64/237512/Docker%20Desktop%20Installer.exe
B. official SHA-256
   89fe3d80a326a2ad521de09b5a89ef04d10c60593604b344f11f433ca7f1f6f0 검증.
C. per-user, WSL2 backend, license accepted 방식으로 Docker Desktop 설치.
   Start-Process <verified-installer> -Wait -WindowStyle Hidden
     -ArgumentList 'install','--user','--backend=wsl-2','--accept-license','--no-windows-containers'
D. tiagopeixoto/graph-tool:release-3.1 pull 후 RepoDigest 기록.
E. network/GPU off 2 GiB toy 항등식 smoke만 실행.
F. 자연 cache graph build, 1M fit/scoring, GPU는 실행하지 않음.
```

Docker image는 현재 tag 표기상 compressed 약 `1.18 GB`다. Docker Desktop 설치와 image pull은 system/network
변경이므로 기존 Cycle 129의 `설치·WSL 우회 금지`를 임의로 무효화하지 않는다. 사용자가 위 범위를 새로
명시 승인하기 전에는 아무것도 설치하거나 실행하지 않는다.

## 공식 근거

- graph-tool Windows/WSL 및 official Docker: https://graph-tool.skewed.de/installation.html
- layered nested SBM: https://graph-tool.skewed.de/static/docs/stable/demos/inference/inference.html#layered-networks
- LayeredBlockState/modify_edge_dS: https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.LayeredBlockState.html
- nested MDL fit signature: https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.minimize_nested_blockmodel_dl.html
- degree-corrected microcanonical law: https://graph-tool.skewed.de/static/docs/stable/autosummary/graph_tool.inference.BlockState.html
- missing-edge likelihood pattern: https://graph-tool.skewed.de/static/docs/stable/demos/reconstruction_direct/reconstruction.html#edge-prediction-as-binary-classification
- official Docker tag: https://hub.docker.com/r/tiagopeixoto/graph-tool/tags
- Docker Desktop Windows install: https://docs.docker.com/desktop/setup/install/windows-install/
- pinned Docker Desktop release/checksum: https://docs.docker.com/desktop/release-notes/
