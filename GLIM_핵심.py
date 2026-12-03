"""GLIM 핵심 — "이게 글림이다" 한 파일.

⚠️ 대외비. 이 파일 하나에 GLIM 인코딩 원리가 통째로 들어 있다.
   외부 공유·논문 게재·오픈소스 금지. (논문에는 "구조적 자질을 결정론적으로
   이진 프레임에 사상한다" 수준까지만 — 논문_부팅팩.md 금지선 1항)

무엇을 뺐나
-----------
학습 루프, 옵티마이저, 스케줄러, 체크포인트 입출력, 코퍼스 적재, 검증 지표,
재개 저장, 실험 게이트 — 전부 뺐다. 그건 실험 살림이지 글림이 아니다.

무엇을 남겼나
-------------
  [1] 글몸        한글 1글자 → 58비트 (학습 0, 결정론)
  [2] 가역        58비트 → 한글 1글자 (임베딩과 갈리는 지점)
  [3] 비트 연산   XNOR + popcount 로 글자 사이 구조 거리
  [4] 몸통        58비트를 그대로 먹는 언어모델 (RWKV — 빌린 부품)
  [5] 시연        위 넷이 실제로 도는 걸 눈으로 확인

  [1][2][3] = 글림 고유 자산.  [4] = 교체 가능한 빌린 몸통.
  이 경계가 이 파일의 핵심이다. 글림3(101)이 [4]를 순수 비트 연산으로
  갈아치우고도 언어가 성립함을 이미 보였다 — 몸통은 글림이 아니다.

실행: python GLIM_핵심.py
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

if hasattr(sys.stdout, "reconfigure"):  # 윈도우 cp949 콘솔에서도 한글/기호 출력
    sys.stdout.reconfigure(encoding="utf-8")


# ════════════════════════════════════════════════════════════════
# [1] 글몸 — 한글 1글자 → 58비트
#     핵심: 룩업 테이블이 아니라 계산식. 학습 파라미터 0.
#     자음/모음의 비트열 길이가 곧 가획(획 더하기) 구조를 담는다.
# ════════════════════════════════════════════════════════════════

CHOSUNG_LIST = list("ㄱㄲㄴㄷㄸㄹㅁㅂㅃㅅㅆㅇㅈㅉㅊㅋㅌㅍㅎ")
JUNGSUNG_LIST = list("ㅏㅐㅑㅒㅓㅔㅕㅖㅗㅘㅙㅚㅛㅜㅝㅞㅟㅠㅡㅢㅣ")
JONGSUNG_LIST = [""] + list("ㄱㄲㄳㄴㄵㄶㄷㄹㄺㄻㄼㄽㄾㄿㅀㅁㅂㅄㅅㅆㅇㅈㅊㅋㅌㅍㅎ")

CONSONANT_BITS = {
    'ㄱ': '1011', 'ㄲ': '10111011', 'ㄴ': '1110', 'ㄷ': '101110',
    'ㄸ': '101110101110', 'ㄹ': '1011101110', 'ㅁ': '11101110',
    'ㅂ': '11111010', 'ㅃ': '1111101011111010', 'ㅅ': '1111',
    'ㅆ': '11111111', 'ㅇ': '0', 'ㅈ': '101111', 'ㅉ': '101111101111',
    'ㅊ': '11101111', 'ㅋ': '101011', 'ㅌ': '10111010', 'ㅍ': '10111110',
    'ㅎ': '11100',
}
VOWEL_BITS = {
    'ㅏ': '1111', 'ㅐ': '111111', 'ㅑ': '11111111', 'ㅒ': '1111111111',
    'ㅓ': '1110', 'ㅔ': '111011', 'ㅕ': '11101110', 'ㅖ': '1110111011',
    'ㅗ': '1000', 'ㅘ': '10001111', 'ㅙ': '1000111111', 'ㅚ': '100011',
    'ㅛ': '10001000', 'ㅜ': '1001', 'ㅝ': '10011110', 'ㅞ': '1001111011',
    'ㅟ': '100111', 'ㅠ': '10011001', 'ㅡ': '10', 'ㅢ': '1011', 'ㅣ': '11',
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

# 58 = (5+16) 초성 + (4+10) 중성 + (5+18) 종성
# 각 칸은 [길이 프리픽스 | 비트열 본체] 구조. 길이를 적어두는 것이 가역의 열쇠다.
CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT
assert TOTAL_BITS == 58

NONHANGUL_CODEPOINT_BITS = 21  # 유니코드 전 영역(max 0x10FFFF)


def _int2b(n: int, width: int) -> str:
    return format(n, f"0{width}b")


def _pad(s: str, width: int) -> str:
    return s.ljust(width, "0")


def _con_bits(jamo: str) -> str:
    return CONSONANT_BITS.get(jamo) or COMPOUND_JONG_BITS.get(jamo, "")


def encode_syllable(char: str) -> list[float] | None:
    """한글 음절 → 58비트. 룩업 없음, 학습 없음, 순수 계산."""
    code = ord(char) - 0xAC00
    if not 0 <= code <= 11171:
        return None
    cho = CHOSUNG_LIST[code // (21 * 28)]
    jung = JUNGSUNG_LIST[(code % (21 * 28)) // 28]
    jong = JONGSUNG_LIST[code % 28]

    cb, jb = CONSONANT_BITS[cho], VOWEL_BITS[jung]
    gb = _con_bits(jong) if jong else ""
    bits = (
        _int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT)
        + _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT)
        + _int2b(len(gb), JONG_LEN_B) + _pad(gb, JONG_SLOT)
    )
    return [float(b) for b in bits]


def encode_nonhangul(char: str) -> list[float] | None:
    """비한글 1글자 → 58비트.

    한글은 초성 길이 프리픽스가 최소 00001이라 00000이 절대 안 나온다.
    그 빈자리를 비한글 표지로 쓰고 코드포인트 21비트를 그대로 적는다.
    여기서도 룩업 테이블은 없다.
    """
    cp = ord(char)
    if cp > 0x10FFFF:
        return None
    bits = (
        "0" * CHO_LEN_B
        + _int2b(cp, NONHANGUL_CODEPOINT_BITS)
        + "0" * (TOTAL_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS)
    )
    return [float(b) for b in bits]


def encode(char: str) -> list[float]:
    return encode_syllable(char) or encode_nonhangul(char) or [0.0] * TOTAL_BITS


# ════════════════════════════════════════════════════════════════
# [2] 가역 — 58비트 → 한글 1글자
#     ★ 여기가 학습형 임베딩과 갈리는 지점.
#     학습된 벡터는 글자로 되돌릴 수 없다. 글몸은 되돌아온다.
#     그래서 글몸은 "표현"이자 동시에 "저장 형식"이 된다.
# ════════════════════════════════════════════════════════════════

_BITS_TO_CON = {v: k for k, v in CONSONANT_BITS.items()}
_BITS_TO_CON.update({v: k for k, v in COMPOUND_JONG_BITS.items()})
_BITS_TO_VOWEL = {v: k for k, v in VOWEL_BITS.items()}


def decode(bits: list[float]) -> str | None:
    """58비트 → 원래 글자. 길이 프리픽스를 읽어 본체를 잘라낸다."""
    s = "".join("1" if b >= 0.5 else "0" for b in bits)
    if len(s) != TOTAL_BITS:
        return None

    p = 0
    cho_len = int(s[p:p + CHO_LEN_B], 2); p += CHO_LEN_B
    cho_body = s[p:p + CHO_SLOT]; p += CHO_SLOT
    jung_len = int(s[p:p + JUNG_LEN_B], 2); p += JUNG_LEN_B
    jung_body = s[p:p + JUNG_SLOT]; p += JUNG_SLOT
    jong_len = int(s[p:p + JONG_LEN_B], 2); p += JONG_LEN_B
    jong_body = s[p:p + JONG_SLOT]

    if cho_len == 0:  # 비한글 표지
        cp = int(s[CHO_LEN_B:CHO_LEN_B + NONHANGUL_CODEPOINT_BITS], 2)
        return chr(cp) if cp else None

    cho = _BITS_TO_CON.get(cho_body[:cho_len])
    jung = _BITS_TO_VOWEL.get(jung_body[:jung_len])
    jong = _BITS_TO_CON.get(jong_body[:jong_len]) if jong_len else ""
    if cho is None or jung is None or (jong_len and jong is None):
        return None

    return chr(
        0xAC00
        + CHOSUNG_LIST.index(cho) * 21 * 28
        + JUNGSUNG_LIST.index(jung) * 28
        + JONGSUNG_LIST.index(jong or "")
    )


# ════════════════════════════════════════════════════════════════
# [3] 비트 연산 — 글자 사이의 구조 거리
#     XNOR + popcount. 곱셈 없음. GPU 없어도 되는 이유.
#     이 한 줄이 FPGA LUT에 그대로 내려간다.
# ════════════════════════════════════════════════════════════════

def pack(char: str) -> int:
    """58비트를 정수 한 덩이로. 실기계에서는 이 형태로 산다."""
    return int("".join(str(int(b)) for b in encode(char)), 2)


def xnor_popcount(a: int, b: int) -> int:
    """두 글몸이 몇 비트나 같은가 = 구조적 닮음 (0~58)."""
    return TOTAL_BITS - bin((a ^ b) & ((1 << TOTAL_BITS) - 1)).count("1")


def similarity(x: str, y: str) -> int:
    return xnor_popcount(pack(x), pack(y))


# ════════════════════════════════════════════════════════════════
# [4] 몸통 — 58비트를 그대로 먹는 언어모델
#     ⚠️ 여기서부터는 빌린 부품이다. RWKV는 글림이 아니다.
#     글림의 기여는 "임베딩 테이블 없이 [1]의 출력을 직결한다"는 것.
#     글림3_101이 이 자리를 순수 비트 연산으로 갈아치우고도 언어가
#     성립함을 보였다 — 즉 몸통은 교체 가능한 소모품이다.
# ════════════════════════════════════════════════════════════════

HIDDEN = 512
N_LAYERS = 6
DECAY_W_MAX = -0.001


class GLIMProjection(nn.Module):
    """58비트 → 은닉. 룩업 테이블(V×d)이 아니라 58×d 한 장.

    어휘가 몇 만이든 이 층의 크기는 58×512로 고정이다. 글자가 늘어도
    파라미터가 안 늘어난다 — 표현이 글자 안에 이미 있기 때문.
    """

    def __init__(self, hidden: int = HIDDEN) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(TOTAL_BITS, hidden), nn.LayerNorm(hidden))

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    """빌린 시간 축 운반 장치. 과거를 고정 크기 상태로 접어 나른다."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        prev = torch.zeros_like(x)
        prev[:, 1:] = x[:, :-1]
        r = torch.sigmoid(self.W_r(torch.sigmoid(self.mu_r) * x
                                   + (1 - torch.sigmoid(self.mu_r)) * prev))
        k = self.W_k(torch.sigmoid(self.mu_k) * x
                     + (1 - torch.sigmoid(self.mu_k)) * prev)
        v = self.W_v(torch.sigmoid(self.mu_v) * x
                     + (1 - torch.sigmoid(self.mu_v)) * prev)

        decay = torch.exp(torch.clamp(self.w, max=DECAY_W_MAX))
        weight = torch.exp(torch.clamp(self.w.view(1, 1, dim) + k, max=30.0))
        wv = weight * v

        num = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        den = torch.zeros(batch, dim, device=x.device, dtype=x.dtype)
        out = torch.empty_like(x)
        for t in range(length):  # 핵심 파일이므로 청크 최적화 없이 정직하게
            out[:, t] = num / (den + 1e-8)
            num = num * decay + wv[:, t]
            den = den * decay + weight[:, t]
        return self.W_o(r * out)


class GLIMBlock(nn.Module):
    def __init__(self, dim: int = HIDDEN) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                nn.Linear(dim * 4, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.tm(self.ln1(x))
        return x + self.cm(self.ln2(x))


class GLIM(nn.Module):
    """글몸 직결 언어모델. 임베딩 테이블 파라미터 0."""

    def __init__(self, vocab_chars: str) -> None:
        super().__init__()
        self.chars = ["\0"] + list(vocab_chars)
        self.char_to_id = {c: i for i, c in enumerate(self.chars)}
        # 어휘의 글몸표는 학습이 아니라 계산으로 만든다 (버퍼, 파라미터 아님)
        self.register_buffer(
            "glim_table",
            torch.tensor([encode(c) for c in self.chars], dtype=torch.float32),
        )
        self.proj = GLIMProjection()
        self.blocks = nn.ModuleList([GLIMBlock() for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, len(self.chars))

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        h = self.proj(self.glim_table[char_ids])
        for block in self.blocks:
            h = block(h)
        return self.head(h)


# ════════════════════════════════════════════════════════════════
# [5] 시연 — 넷이 실제로 도는 것
# ════════════════════════════════════════════════════════════════

def demo() -> None:
    line = "─" * 58

    print(f"\n[1] 글몸 — 한글 1글자 = 58비트 (학습 파라미터 0)\n{line}")
    for ch in "강글밝A ":
        bits = "".join(str(int(b)) for b in encode(ch))
        print(f"  {ch!r:>5} → {bits}")

    print(f"\n[2] 가역 — 비트에서 글자가 되돌아온다\n{line}")
    ok = 0
    for code in range(0xAC00, 0xD7A4):
        ch = chr(code)
        if decode(encode(ch)) == ch:
            ok += 1
    print(f"  한글 음절 전수 왕복: {ok:,} / 11,172  "
          f"({'완전가역 PASS' if ok == 11172 else '실패'})")
    for ch in "A. 7":
        print(f"  비한글 {ch!r} → 왕복 {decode(encode(ch))!r}")

    print(f"\n[3] 비트 연산 — XNOR+popcount 구조 거리 (곱셈 0)\n{line}")
    for a, b in [("강", "강"), ("강", "간"), ("강", "ang".upper()[0]),
                 ("바", "파"), ("바", "빠"), ("가", "나")]:
        print(f"  {a} ↔ {b} : {similarity(a, b):>2} / 58 비트 일치")
    print("  ※ 가획 관계(바-파-빠)가 비트 거리로 드러난다 — 학습한 적 없음")

    print(f"\n[4] 몸통 — 글몸을 그대로 먹는 언어모델\n{line}")
    sentence = "한글은 이진수다"
    vocab = "".join(
        sorted(set(chr(c) for c in range(0xAC00, 0xAC00 + 2000))
               | set(sentence) | set(" .,?!"))
    )
    model = GLIM(vocab)
    total = sum(p.numel() for p in model.parameters())
    proj = sum(p.numel() for p in model.proj.parameters())
    lookup_equivalent = len(model.chars) * HIDDEN
    print(f"  어휘 {len(model.chars):,}자, 전체 파라미터 {total:,}")
    print(f"  입력 표현층 {proj:,}  (58×512+α, 어휘 크기와 무관)")
    print(f"  같은 일을 임베딩 테이블로 하면 {lookup_equivalent:,} "
          f"→ 글림은 {lookup_equivalent / proj:.0f}배 작다")

    x = torch.tensor([[model.char_to_id[c] for c in sentence]])
    with torch.no_grad():
        logits = model(x)
    print(f"  forward 통과: 입력 {tuple(x.shape)} → logits {tuple(logits.shape)}")

    print(f"\n{line}")
    print("  [1][2][3] = 글림 고유 자산 (학습 0, 가역, 비트 연산)")
    print("  [4]       = 교체 가능한 빌린 몸통 (RWKV)")
    print("  글림3_101이 [4]를 순수 비트 연산으로 갈아치우고도 언어 성립함.")
    print(f"{line}\n")


if __name__ == "__main__":
    demo()
