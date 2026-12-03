#!/usr/bin/env python3
"""
GLIM Bit-Native Engine
━━━━━━━━━━━━━━━━━━━━━━
문자열 연산 zero. 컴퓨터 이진수를 직접 끌어와 계산한다.

원리:
  ㅣ = 1  (획이 있다)
  ㅇ = 0  (획이 없다)
  ㅡ = 1을 눕힌 것

인코딩:
  0  → 0b0   (1bit)  ㅇ
  1x → 0b10  (2bit)  ㅡ
  1y → 0b11  (2bit)  ㅣ

모든 연산은 정수 비트시프트와 OR로만 수행.
문자열 파싱 없음. numpy 변환 없음.

Created by JOHNKOOM + 루미
"""


# ╔═══════════════════════════════════════════════════════════╗
# ║  비트 원소 — 진짜 이진수                                 ║
# ╚═══════════════════════════════════════════════════════════╝

# (값, 비트길이) 튜플
O  = (0b0,  1)   # ㅇ: 0
X  = (0b10, 2)   # ㅡ: 1+방향0
Y  = (0b11, 2)   # ㅣ: 1+방향1

# 위치 코드
POS_CHO  = (0b00, 2)
POS_JUNG = (0b01, 2)
POS_JONG = (0b10, 2)

# 방향 비트
DIR_UP    = (0b00, 2)
DIR_DOWN  = (0b01, 2)
DIR_LEFT  = (0b10, 2)
DIR_RIGHT = (0b11, 2)


# ╔═══════════════════════════════════════════════════════════╗
# ║  비트 팩킹 — 핵심 연산                                   ║
# ╚═══════════════════════════════════════════════════════════╝

def pack(*elements):
    """비트 원소들을 왼쪽→오른쪽으로 팩킹.

    pack(X, Y) = 0b1011, 4bits
    문자열 concat "10"+"11" 대신 (0b10 << 2) | 0b11
    """
    bits = 0
    length = 0
    for val, vlen in elements:
        bits = (bits << vlen) | val
        length += vlen
    return (bits, length)


def unpack(bits, length):
    """팩킹된 정수 → 원소 시퀀스 복원 (디코딩용)"""
    elements = []
    pos = length - 1
    while pos >= 0:
        if (bits >> pos) & 1 == 0:
            # 최상위가 0 → ㅇ (1bit)
            elements.append(O)
            pos -= 1
        else:
            # 최상위가 1 → 다음 비트로 방향 판별 (2bit)
            if pos >= 1:
                pair = (bits >> (pos - 1)) & 0b11
                elements.append((pair, 2))
                pos -= 2
            else:
                pos -= 1
    return elements


# ╔═══════════════════════════════════════════════════════════╗
# ║  자음 비트 매핑                                          ║
# ╚═══════════════════════════════════════════════════════════╝

CONSONANT_BITS = {
    'ㄱ': pack(X, Y),
    'ㄲ': pack(X, Y, X, Y),
    'ㄴ': pack(Y, X),
    'ㄷ': pack(X, Y, X),
    'ㄸ': pack(X, Y, X, X, Y, X),
    'ㄹ': pack(X, Y, X, Y, X),
    'ㅁ': pack(Y, X, Y, X),
    'ㅂ': pack(Y, Y, X, X),
    'ㅃ': pack(Y, Y, X, X, Y, Y, X, X),
    'ㅅ': pack(Y, Y),
    'ㅆ': pack(Y, Y, Y, Y),
    'ㅇ': pack(O,),
    'ㅈ': pack(X, Y, Y),
    'ㅉ': pack(X, Y, Y, X, Y, Y),
    'ㅊ': pack(Y, X, Y, Y),
    'ㅋ': pack(X, X, Y),
    'ㅌ': pack(X, Y, X, X),
    'ㅍ': pack(X, Y, Y, X),
    'ㅎ': pack(Y, X, O),
}

# 복합 종성
COMPOUND_JONG_BITS = {}
_pairs = [
    ('ㄳ', 'ㄱ', 'ㅅ'), ('ㄵ', 'ㄴ', 'ㅈ'), ('ㄶ', 'ㄴ', 'ㅎ'),
    ('ㄺ', 'ㄹ', 'ㄱ'), ('ㄻ', 'ㄹ', 'ㅁ'), ('ㄼ', 'ㄹ', 'ㅂ'),
    ('ㄽ', 'ㄹ', 'ㅅ'), ('ㄾ', 'ㄹ', 'ㅌ'), ('ㄿ', 'ㄹ', 'ㅍ'),
    ('ㅀ', 'ㄹ', 'ㅎ'), ('ㅄ', 'ㅂ', 'ㅅ'),
]
for compound, c1, c2 in _pairs:
    b1, l1 = CONSONANT_BITS[c1]
    b2, l2 = CONSONANT_BITS[c2]
    COMPOUND_JONG_BITS[compound] = ((b1 << l2) | b2, l1 + l2)


# ╔═══════════════════════════════════════════════════════════╗
# ║  모음 비트 매핑                                          ║
# ╚═══════════════════════════════════════════════════════════╝

VOWEL_BITS = {
    'ㅏ': pack(Y, DIR_RIGHT),
    'ㅐ': pack(Y, DIR_RIGHT, Y),
    'ㅑ': pack(Y, DIR_RIGHT, Y, DIR_RIGHT),
    'ㅒ': pack(Y, DIR_RIGHT, Y, DIR_RIGHT, Y),
    'ㅓ': pack(Y, DIR_LEFT),
    'ㅔ': pack(Y, DIR_LEFT, Y),
    'ㅕ': pack(Y, DIR_LEFT, Y, DIR_LEFT),
    'ㅖ': pack(Y, DIR_LEFT, Y, DIR_LEFT, Y),
    'ㅗ': pack(X, DIR_UP),
    'ㅘ': pack(X, DIR_UP, Y, DIR_RIGHT),
    'ㅙ': pack(X, DIR_UP, Y, DIR_RIGHT, Y),
    'ㅚ': pack(X, DIR_UP, Y),
    'ㅛ': pack(X, DIR_UP, X, DIR_UP),
    'ㅜ': pack(X, DIR_DOWN),
    'ㅝ': pack(X, DIR_DOWN, Y, DIR_LEFT),
    'ㅞ': pack(X, DIR_DOWN, Y, DIR_LEFT, Y),
    'ㅟ': pack(X, DIR_DOWN, Y),
    'ㅠ': pack(X, DIR_DOWN, X, DIR_DOWN),
    'ㅡ': pack(X,),
    'ㅢ': pack(X, Y),
    'ㅣ': pack(Y,),
}


# ╔═══════════════════════════════════════════════════════════╗
# ║  유니코드 분해 테이블                                    ║
# ╚═══════════════════════════════════════════════════════════╝

CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ',
                'ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ',
                 'ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']

JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ',
                 'ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ',
                 'ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']


# ╔═══════════════════════════════════════════════════════════╗
# ║  인코딩 함수                                             ║
# ╚═══════════════════════════════════════════════════════════╝

def decompose(char):
    """한글 음절 → (초성, 중성, 종성)"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def get_consonant(jamo):
    """자음 → (비트값, 비트길이)"""
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return (0, 0)


def encode_syllable(char):
    """한글 음절 → 하나의 정수 (비트 팩킹)

    반환: (정수값, 총 비트길이)
    이게 핵심. 문자열 없이 정수 하나로 음절 전체 표현.
    """
    result = decompose(char)
    if result is None:
        return None
    cho, jung, jong = result

    # 초성
    bits, length = POS_CHO
    cb, cl = get_consonant(cho)
    bits = (bits << cl) | cb
    length += cl

    # 중성
    pb, pl = POS_JUNG
    bits = (bits << pl) | pb
    length += pl
    vb, vl = VOWEL_BITS[jung]
    bits = (bits << vl) | vb
    length += vl

    # 종성
    if jong:
        pb, pl = POS_JONG
        bits = (bits << pl) | pb
        length += pl
        jb, jl = get_consonant(jong)
        bits = (bits << jl) | jb
        length += jl

    return (bits, length)


def encode_word(text):
    """단어 → 음절별 (정수, 길이) 리스트"""
    result = []
    for ch in text:
        if '\uAC00' <= ch <= '\uD7A3':
            encoded = encode_syllable(ch)
            if encoded:
                result.append(encoded)
    return result


def encode_word_flat(text):
    """단어 전체 → 하나의 정수로 팩킹"""
    syllables = encode_word(text)
    if not syllables:
        return (0, 0)
    bits = 0
    length = 0
    for val, vlen in syllables:
        bits = (bits << vlen) | val
        length += vlen
    return (bits, length)


# ╔═══════════════════════════════════════════════════════════╗
# ║  분석/표시 유틸                                          ║
# ╚═══════════════════════════════════════════════════════════╝

def to_bin_str(bits, length):
    """정수 → 이진수 문자열 (표시용)"""
    if length == 0:
        return "0"
    return format(bits, f'0{length}b')


def to_symbolic(bits, length):
    """정수 → 사람이 읽을 수 있는 기호 (표시용)"""
    symbols = []
    pos = length - 1
    while pos >= 0:
        if (bits >> pos) & 1 == 0:
            symbols.append('0')
            pos -= 1
        else:
            if pos >= 1:
                pair = (bits >> (pos - 1)) & 0b11
                symbols.append('1x' if pair == 0b10 else '1y')
                pos -= 2
            else:
                symbols.append('1')
                pos -= 1
    return ' '.join(symbols)


def hamming_distance(a_bits, a_len, b_bits, b_len):
    """두 비트열의 해밍 거리 — XOR 한방"""
    if a_len != b_len:
        # 길이 맞추기: 짧은 쪽 왼쪽 패딩
        max_len = max(a_len, b_len)
        a_bits = a_bits << (max_len - a_len)
        b_bits = b_bits << (max_len - b_len)
    xor = a_bits ^ b_bits
    return bin(xor).count('1')


def bit_similarity(a_bits, a_len, b_bits, b_len):
    """비트 유사도 = 1 - (해밍거리 / 최대길이)"""
    max_len = max(a_len, b_len)
    if max_len == 0:
        return 1.0
    dist = hamming_distance(a_bits, a_len, b_bits, b_len)
    return 1.0 - dist / max_len


# ╔═══════════════════════════════════════════════════════════╗
# ║  실험                                                    ║
# ╚═══════════════════════════════════════════════════════════╝

def run():
    print()
    print("  GLIM Bit-Native Engine")
    print("  문자열 연산 zero. 이진수 직접 연산.")
    print()

    # ── 1. 음절 인코딩 비교 ──
    print(f"{'='*60}")
    print(f"  1. 음절 인코딩: 문자열 vs 네이티브 이진수")
    print(f"{'='*60}")

    for word in ['글림', '한글', '세종']:
        print(f"\n  \"{word}\"")
        for ch in word:
            if '\uAC00' <= ch <= '\uD7A3':
                result = decompose(ch)
                cho, jung, jong = result
                bits, length = encode_syllable(ch)
                jamo_str = f"{cho}+{jung}" + (f"+{jong}" if jong else "")
                print(f"    [{ch}] {jamo_str}")
                print(f"         정수: {bits}")
                print(f"         이진: {to_bin_str(bits, length)}")
                print(f"         기호: {to_symbolic(bits, length)}")
                print(f"         길이: {length}bit (Unicode 16bit)")

    # ── 2. 단어 전체 팩킹 ──
    print(f"\n{'='*60}")
    print(f"  2. 단어 → 하나의 정수")
    print(f"{'='*60}")

    for word in ['글림', '한글', '세종', '대한민국']:
        bits, length = encode_word_flat(word)
        print(f"\n  \"{word}\"")
        print(f"    정수값: {bits}")
        print(f"    이진수: {to_bin_str(bits, length)}")
        print(f"    GLIM:   {length}bit")
        print(f"    Unicode: {len(word) * 16}bit")
        print(f"    비율:   {length / (len(word) * 16):.0%}")

    # ── 3. XOR 비트 연산으로 유사도 ──
    print(f"\n{'='*60}")
    print(f"  3. XOR 한방 유사도 (비트 직접 연산)")
    print(f"{'='*60}")

    pairs = [
        ('ㄱ', 'ㅋ', '가획 관계'),
        ('ㄴ', 'ㄷ', '가획 관계'),
        ('ㄱ', 'ㅂ', '무관'),
    ]
    print(f"\n  {'자음쌍':^10} {'XOR':^12} {'해밍':^6} {'유사도':^8} {'관계'}")
    print(f"  {'─'*50}")
    for c1, c2, desc in pairs:
        b1, l1 = CONSONANT_BITS[c1]
        b2, l2 = CONSONANT_BITS[c2]
        max_l = max(l1, l2)
        xor = (b1 << (max_l - l1)) ^ (b2 << (max_l - l2))
        dist = bin(xor).count('1')
        sim = 1.0 - dist / max_l
        print(f"  {c1}-{c2}      "
              f"{to_bin_str(xor, max_l):^12} "
              f"{dist:^6} "
              f"{sim:^8.3f} "
              f"{desc}")

    # ── 4. 음절 유사도 ──
    print(f"\n  {'음절쌍':^10} {'해밍':^6} {'유사도':^8} {'설명'}")
    print(f"  {'─'*50}")
    syllable_pairs = [
        ('가', '카', '가획 (ㄱ→ㅋ)'),
        ('나', '다', '가획 (ㄴ→ㄷ)'),
        ('가', '나', '다른 초성'),
        ('가', '거', '같은 초성, 다른 모음'),
        ('한', '글', '완전 다름'),
    ]
    for c1, c2, desc in syllable_pairs:
        b1, l1 = encode_syllable(c1)
        b2, l2 = encode_syllable(c2)
        sim = bit_similarity(b1, l1, b2, l2)
        dist = hamming_distance(b1, l1, b2, l2)
        print(f"  {c1}-{c2}      {dist:^6} {sim:^8.3f} {desc}")

    # ── 5. 비트 연산 속도 의미 ──
    print(f"\n{'='*60}")
    print(f"  4. 핵심: 왜 네이티브 이진수인가")
    print(f"{'='*60}")

    b1, l1 = encode_syllable('한')
    b2, l2 = encode_syllable('글')
    xor = (b1 << max(0, l2 - l1)) ^ (b2 << max(0, l1 - l2))

    print(f"""
  문자열 방식:
    "001110001011110" + "0010110110101011010" → concat, 비교, 파싱

  네이티브 방식:
    {bits} ^ {b2} → {xor}  (CPU 1클럭)

  한글 음절 하나가 정수 하나.
  단어 하나가 정수 하나.
  비교는 XOR 한 번.

  문자열: O(n) 문자 비교
  네이티브: O(1) 비트 연산

  GLIM Bit-Native: 한글이 곧 이진수다.
  Created by JOHNKOOM + 루미
""")


if __name__ == '__main__':
    run()
