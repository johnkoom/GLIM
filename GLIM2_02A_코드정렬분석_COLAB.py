# ============================================================
# GLIM2 02A — 코드 정렬 분석 (학습 없음, rank58 ckpt 재활용, CPU 가능)
# ============================================================
# 질문: rank58이 스스로 학습한 58차원 음절 코드(out.weight 행)는
#       글림 58비트 코드와 얼마나 정렬돼 있는가?
#
# 왜 중요한가 (02B aux loss의 사전 정찰):
#   - 자발 정렬 존재 → "데이터가 설계한 코드"가 글림 기하를 부분 재발견한 것.
#     02B의 bit auxiliary 압력은 순풍 — 싸게 먹힘.
#   - 직교 → aux는 태스크 최적과 싸우는 역풍 — 02B 회의적, rare 지표 개선만 노림.
#
# 측정 4종 (한글 음절만, UNK/비한글 제외):
#   [A1] 선형 설명력 R²: 글림 pm(±1) → 학습 코드 L 최소제곱 회귀.
#        빈도층별(전체/고빈도≥100/저빈도<100) — 저빈도 코드는 그래디언트 부족으로
#        원래 부실하므로 분리 측정.
#   [A2] 이웃 보존율: 해밍 top-10 이웃 vs 학습 코드 cosine top-10 이웃의 Jaccard.
#        랜덤 기준선과 비교.
#   [A3] 가획쌍 정렬: 학습 코드 공간에서의 GahGap (가획쌍 cos − 랜덤쌍 cos).
#   [A4] 비트별 복원 R²: 학습 코드 L → 각 글림 비트 j 선형 복원 R²_j.
#        glim3_01의 MI 지도와 상관 — "분포 유효 축일수록 자발 정렬?"을 교차 검증.
#
# 해석 가이드 (킬 기준 아님 — 분석):
#   R²(고빈도) > 0.3 = 자발 정렬 뚜렷 / 0.1~0.3 = 부분 / < 0.1 = 사실상 직교
#
# 주의: out.bias는 유니그램 빈도 흡수 항이라 기하 분석에서 제외.
# ============================================================

import os
import json

import numpy as np
import torch

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("google.colab unavailable; skipping Drive mount.")

CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_DIR = '/content/drive/MyDrive/'
CKPT_PATH = SAVE_DIR + 'glim2_01_rank58.pt'
MI_JSON = SAVE_DIR + 'glim3_01_results.json'     # 있으면 A4 교차 검증
RESULTS_PATH = SAVE_DIR + 'glim2_02a_results.json'

VOCAB_CHARS = 200_000_000      # GLIM2_01과 동일 — char2idx 재현에 필수
FREQ_CHARS = 50_000_000        # 빈도층 계산용 (GLIM2_01 학습 슬라이스)
FREQ_HI = 100
SEED = 42
GAHWOEK_PAIRS = [('가','카'), ('다','타'), ('바','파'), ('자','차'),
                 ('가','까'), ('사','싸'), ('가','강'), ('간','갇')]

# ============================================================
# [SECTION 1] GLIM ENCODER — 58비트 구조 정보 추출
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ':'1011', 'ㄲ':'10111011', 'ㄴ':'1110', 'ㄷ':'101110', 'ㄸ':'101110101110',
    'ㄹ':'1011101110', 'ㅁ':'11101110', 'ㅂ':'11111010', 'ㅃ':'1111101011111010',
    'ㅅ':'1111', 'ㅆ':'11111111', 'ㅇ':'0', 'ㅈ':'101111', 'ㅉ':'101111101111',
    'ㅊ':'11101111', 'ㅋ':'101011', 'ㅌ':'10111010', 'ㅍ':'10111110', 'ㅎ':'11100'
}

VOWEL_BITS = {
    'ㅏ':'1111', 'ㅐ':'111111', 'ㅑ':'11111111', 'ㅒ':'1111111111',
    'ㅓ':'1110', 'ㅔ':'111011', 'ㅕ':'11101110', 'ㅖ':'1110111011',
    'ㅗ':'1000', 'ㅘ':'10001111', 'ㅙ':'1000111111', 'ㅚ':'100011',
    'ㅛ':'10001000', 'ㅜ':'1001', 'ㅝ':'10011110', 'ㅞ':'1001111011',
    'ㅟ':'100111', 'ㅠ':'10011001', 'ㅡ':'10', 'ㅢ':'1011', 'ㅣ':'11'
}

COMPOUND_JONG_BITS = {
    'ㄳ': CONSONANT_BITS['ㄱ'] + CONSONANT_BITS['ㅅ'],
    'ㄵ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅈ'],
    'ㄶ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅎ'],
    'ㄺ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㄱ'],
    'ㄻ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅁ'],
    'ㄼ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅂ'],
    'ㄽ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅅ'],
    'ㄾ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅌ'],
    'ㄿ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅍ'],
    'ㅀ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅎ'],
    'ㅄ': CONSONANT_BITS['ㅂ'] + CONSONANT_BITS['ㅅ'],
}

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT  # 58

def _int2b(n, w):
    return format(n, f'0{w}b')

def _pad(s, w):
    return s.ljust(w, '0')

def _get_con_bits(jamo):
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''

def encode_syllable_58bit(char):
    """한글 음절 → 58비트 float 텐서"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho = CHOSUNG_LIST[cho_i]
    jung = JUNGSUNG_LIST[jung_i]
    jong = JONGSUNG_LIST[jong_i]
    cb = CONSONANT_BITS[cho]
    jb = VOWEL_BITS[jung]
    jjb = _get_con_bits(jong) if jong else ""
    bits_str = (_int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT) +
                _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT) +
                _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT))
    return [float(b) for b in bits_str]


NONHANGUL_CODEPOINT_BITS = 21  # 유니코드 전 영역 (max 0x10FFFF) 표현 가능

def encode_nonhangul_58bit(char):
    """비한글 1문자 → 58비트 (v34 발견 2 수리).

    한글 음절은 초성 길이 프리픽스가 최소 00001 → 프리픽스 00000은 한글에서
    절대 등장 불가. 이를 비한글 마커로 쓰고 코드포인트 21비트를 뒤에 직접 인코딩.
    공백/마침표/쉼표/따옴표가 입력 차원에서 서로 구분됨 (룩업 없는 계산식 유지).
    """
    cp = ord(char)
    if cp > 0x10FFFF:
        return None
    bits_str = ('0' * CHO_LEN_B
                + _int2b(cp, NONHANGUL_CODEPOINT_BITS)
                + '0' * (TOTAL_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS))
    return [float(b) for b in bits_str]


# ============================================================
# [SECTION 2] 글림식 구조 피처 테이블 구축 (58비트 고정)
# ============================================================
# v32: 본체 = 58비트만 사용 (v31 기준: 부가 채널 71d-58d는 substrate 신호 추가 약함)
# build_struct_feature(char) → 58 float
# build_struct_table(char2idx) → (V, 58) tensor

STRUCT_DIM = 58

def build_struct_feature(char, nonhangul_mode=False):
    """문자 → 58차원 구조 피처 벡터.

    한글: 58비트 그대로 (v33 동일).
    비한글: nonhangul_mode=True면 코드포인트 인코딩(v34 발견 2 수리),
            False면 0벡터(v33 동작 그대로 — base/decay_spread 트랙용).
    <UNK> 등 다문자 토큰은 항상 0벡터.
    """
    feat = [0.0] * STRUCT_DIM

    if len(char) == 1 and '가' <= char <= '힣':
        bits = encode_syllable_58bit(char)
        if bits is not None:
            feat[0:58] = bits
        return feat

    if nonhangul_mode and len(char) == 1:
        bits = encode_nonhangul_58bit(char)
        if bits is not None:
            feat[0:58] = bits
    return feat


def build_struct_table(char2idx, nonhangul_mode=False):
    """vocab 전체의 구조 피처 테이블 (V, 58)."""
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    table = torch.zeros(V, STRUCT_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        feat = build_struct_feature(char, nonhangul_mode=nonhangul_mode)
        table[idx] = torch.tensor(feat, dtype=torch.float32)
    nonzero = (table.abs().sum(dim=1) > 0).sum().item()
    print(f"[STRUCT] table built: V={V}, dim={STRUCT_DIM}, "
          f"nonzero_rows={nonzero}, nonhangul_mode={nonhangul_mode}")
    return table




# ── vocab 재현 (GLIM2_01과 동일 절차 — 순서까지 일치해야 ckpt 인덱스가 맞음) ──
assert os.path.exists(CORPUS_PATH), CORPUS_PATH
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text_full = f.read(VOCAB_CHARS)
chars = sorted(set(text_full))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char = {v: k for k, v in char2idx.items()}
V = len(char2idx)
print(f"[VOCAB] V={V}")

freq = np.zeros(V, dtype=np.int64)
ids_freq = np.fromiter((char2idx.get(c, 0) for c in text_full[:FREQ_CHARS]),
                       dtype=np.int64, count=min(FREQ_CHARS, len(text_full)))
np.add.at(freq, ids_freq, 1)
del text_full, ids_freq

struct_table = build_struct_table(char2idx, nonhangul_mode=True)   # (V, 58) cpu
PM = (struct_table.numpy() * 2.0 - 1.0)

# ── ckpt 로드: 학습 코드 L = out.weight (V, 58) ──
assert os.path.exists(CKPT_PATH), CKPT_PATH
ckpt = torch.load(CKPT_PATH, map_location='cpu')
state = ckpt['model_state']
L = state['out.weight'].float().numpy()            # (V, 58)
print(f"[CKPT] rank58 loaded | out.weight {L.shape} | val_ppl(참고)={ckpt.get('val_ppl')}")

# ── 한글 음절 마스크 + 빈도층 ──
is_h = np.array([len(idx2char.get(i, '')) == 1 and '가' <= idx2char.get(i, '') <= '힣'
                 for i in range(V)])
hi = is_h & (freq >= FREQ_HI)
lo = is_h & (freq > 0) & (freq < FREQ_HI)
print(f"[SET] hangul={is_h.sum()} | freq>={FREQ_HI}: {hi.sum()} | 1<=freq<{FREQ_HI}: {lo.sum()}")

def r2_fit(X, Y):
    """Y ≈ [X,1] W 최소제곱 → 전체 R² (Y 분산 대비 잔차)."""
    Xb = np.concatenate([X, np.ones((len(X), 1))], axis=1)
    W, *_ = np.linalg.lstsq(Xb, Y, rcond=None)
    resid = Y - Xb @ W
    ss_res = float((resid ** 2).sum())
    ss_tot = float(((Y - Y.mean(0)) ** 2).sum())
    return 1.0 - ss_res / max(ss_tot, 1e-12), W

# [A1] 글림 pm → 학습 코드 L
print("\n[A1] 글림 비트 → 학습 코드 선형 설명력")
results = {}
for name, m in [('all_hangul', is_h), (f'freq>={FREQ_HI}', hi), (f'freq<{FREQ_HI}', lo)]:
    if m.sum() < 60:
        continue
    r2, _ = r2_fit(PM[m], L[m])
    results[f'A1_R2_{name}'] = r2
    print(f"  {name:<14} n={int(m.sum()):>5} R² = {r2:.4f}")

# [A2] 이웃 보존율 (고빈도 한글에서 측정 — 코드가 실제로 학습된 집단)
print("\n[A2] 이웃 보존율 (해밍 top-10 vs 학습코드 cosine top-10, Jaccard)")
rng = np.random.default_rng(SEED)
cand = np.where(hi)[0]
sample = rng.choice(cand, size=min(300, len(cand)), replace=False)
PMh, Lh = PM[cand], L[cand]
Lh_n = Lh / (np.linalg.norm(Lh, axis=1, keepdims=True) + 1e-9)
pos = {int(g): k for k, g in enumerate(cand)}
jac, jac_rand = [], []
for si in sample:
    k = pos[int(si)]
    ham = np.abs(PMh - PMh[k]).sum(1) / 2.0
    ham[k] = 1e9
    nn_h = set(np.argsort(ham)[:10].tolist())
    cs = Lh_n @ Lh_n[k]
    cs[k] = -1e9
    nn_l = set(np.argsort(-cs)[:10].tolist())
    jac.append(len(nn_h & nn_l) / len(nn_h | nn_l))
    nn_r = set(rng.choice(len(cand), 10, replace=False).tolist())
    jac_rand.append(len(nn_h & nn_r) / len(nn_h | nn_r))
results['A2_jaccard'] = float(np.mean(jac))
results['A2_jaccard_random'] = float(np.mean(jac_rand))
print(f"  Jaccard = {np.mean(jac):.4f} (랜덤 기준선 {np.mean(jac_rand):.4f})")

# [A3] 학습 코드 공간의 가획 GahGap
print("\n[A3] 학습 코드 공간 가획쌍 정렬")
def cosv(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
close = [cosv(L[char2idx[a]], L[char2idx[b]]) for a, b in GAHWOEK_PAIRS
         if a in char2idx and b in char2idx]
h_ids = np.where(is_h)[0]
far = [cosv(L[a], L[b]) for a, b in
       (rng.choice(h_ids, 2, replace=False) for _ in range(200))]
results['A3_close'] = float(np.mean(close))
results['A3_far'] = float(np.mean(far))
results['A3_gap'] = float(np.mean(close) - np.mean(far))
print(f"  close={np.mean(close):+.4f} far={np.mean(far):+.4f} gap={results['A3_gap']:+.4f}")

# [A4] 학습 코드 → 각 글림 비트 복원 R² + MI 상관
print("\n[A4] 비트별 복원 R² (학습 코드 → 글림 비트)")
r2_bits = np.zeros(58)
Xh = L[hi]
for j in range(58):
    r2_bits[j], _ = r2_fit(Xh, PM[hi][:, j:j+1])
results['A4_r2_bits_mean'] = float(r2_bits.mean())
top = np.argsort(-r2_bits)[:10]
def region(j):
    if j < 5: return 'cho_len'
    if j < 21: return 'cho_slot'
    if j < 25: return 'jung_len'
    if j < 35: return 'jung_slot'
    if j < 40: return 'jong_len'
    return 'jong_slot'
print(f"  평균 R²={r2_bits.mean():.4f} | top: " +
      ", ".join(f"{int(j)}({region(int(j))},{r2_bits[j]:.3f})" for j in top))
if os.path.exists(MI_JSON):
    mi = np.array(json.load(open(MI_JSON, encoding='utf-8'))['mi_weights'])
    corr = float(np.corrcoef(mi, r2_bits)[0, 1])
    results['A4_corr_with_MI'] = corr
    print(f"  MI 지도와 상관 = {corr:+.4f} (양수면: 분포 유효 축일수록 자발 정렬)")

# ── 종합 ──
print(f"\n{'='*70}")
r2h = results.get(f'A1_R2_freq>={FREQ_HI}', float('nan'))
if r2h > 0.3:
    verdict = "자발 정렬 뚜렷 — 02B aux는 순풍. rare 프라이어 공급 기대."
elif r2h > 0.1:
    verdict = "부분 정렬 — 02B aux는 약한 λ + rare 지표 1순위로 신중 진행."
else:
    verdict = "사실상 직교 — 02B aux는 태스크와 역풍 예상. 회의적 사전 등록."
results['verdict'] = verdict
print(f"[판정] R²(고빈도)={r2h:.4f} → {verdict}")
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(results, f, ensure_ascii=False, indent=2, default=float)
print(f"[SAVE] {RESULTS_PATH}")
