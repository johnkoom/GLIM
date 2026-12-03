"""
GLIM (글림) Bit Encoding System
================================
한글의 기하학적 구조를 비트쌍으로 인코딩하는 시스템

설계 원리:
- 1x (10): 수평 획 (ㅡ)
- 1y (11): 수직 획 (ㅣ)  
- 0  (0) : 비어있음 (ㅇ)

위치 코드:
- 00: 초성
- 01: 중성
- 10: 종성

모음 방향 비트:
- ↑ (00): 상 (ㅗ = 1x ↑)
- ↓ (01): 하 (ㅜ = 1x ↓)
- ← (10): 좌 (ㅓ = 1y ←)
- → (11): 우 (ㅏ = 1y →)
"""


# ============================================================
# 비트 원소 정의
# ============================================================
X = "10"     # 1x: 수평 획
Y = "11"     # 1y: 수직 획
O = "0"      # 0:  ㅇ (비어있음)

# 위치 코드
POS_CHO = "00"   # 초성
POS_JUNG = "01"  # 중성
POS_JONG = "10"  # 종성

# 모음 방향 비트
DIR_UP    = "00"  # ↑ 상
DIR_DOWN  = "01"  # ↓ 하
DIR_LEFT  = "10"  # ← 좌
DIR_RIGHT = "11"  # → 우


# ============================================================
# 자음 비트 매핑 (water flow 기반 기하학적 분해)
# ============================================================
CONSONANT_BITS = {
    'ㄱ': X+Y,
    'ㄲ': X+Y+X+Y,
    'ㄴ': Y+X,
    'ㄷ': X+Y+X,
    'ㄸ': X+Y+X+X+Y+X,
    'ㄹ': X+Y+X+Y+X,
    'ㅁ': Y+X+Y+X,
    'ㅂ': Y+Y+X+X,
    'ㅃ': Y+Y+X+X+Y+Y+X+X,
    'ㅅ': Y+Y,
    'ㅆ': Y+Y+Y+Y,
    'ㅇ': O,
    'ㅈ': X+Y+Y,
    'ㅉ': X+Y+Y+X+Y+Y,
    'ㅊ': Y+X+Y+Y,
    'ㅋ': X+X+Y,
    'ㅌ': X+Y+X+X,
    'ㅍ': X+Y+Y+X,
    'ㅎ': Y+X+O,
}

# 복합 종성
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


# ============================================================
# 모음 비트 매핑 (기반축 + 방향)
# ============================================================
VOWEL_BITS = {
    'ㅏ': Y+DIR_RIGHT,
    'ㅐ': Y+DIR_RIGHT+Y,
    'ㅑ': Y+DIR_RIGHT+Y+DIR_RIGHT,
    'ㅒ': Y+DIR_RIGHT+Y+DIR_RIGHT+Y,
    'ㅓ': Y+DIR_LEFT,
    'ㅔ': Y+DIR_LEFT+Y,
    'ㅕ': Y+DIR_LEFT+Y+DIR_LEFT,
    'ㅖ': Y+DIR_LEFT+Y+DIR_LEFT+Y,
    'ㅗ': X+DIR_UP,
    'ㅘ': X+DIR_UP+Y+DIR_RIGHT,
    'ㅙ': X+DIR_UP+Y+DIR_RIGHT+Y,
    'ㅚ': X+DIR_UP+Y,
    'ㅛ': X+DIR_UP+X+DIR_UP,
    'ㅜ': X+DIR_DOWN,
    'ㅝ': X+DIR_DOWN+Y+DIR_LEFT,
    'ㅞ': X+DIR_DOWN+Y+DIR_LEFT+Y,
    'ㅟ': X+DIR_DOWN+Y,
    'ㅠ': X+DIR_DOWN+X+DIR_DOWN,
    'ㅡ': X,
    'ㅢ': X+Y,
    'ㅣ': Y,
}


# ============================================================
# 유니코드 한글 분해
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ',
                'ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ',
                 'ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']

JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ',
                 'ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ',
                 'ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']


def decompose_syllable(char):
    """한글 음절을 초성, 중성, 종성으로 분해"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def get_consonant_bits(jamo):
    """자음의 GLIM 비트열 반환"""
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return None


def get_vowel_bits(jamo):
    """모음의 GLIM 비트열 반환"""
    return VOWEL_BITS.get(jamo)


# ============================================================
# GLIM 인코딩
# ============================================================
def encode_syllable(char):
    """한글 음절 하나를 GLIM 비트열로 인코딩"""
    result = decompose_syllable(char)
    if result is None:
        return None
    cho, jung, jong = result
    bits = ""
    cho_bits = get_consonant_bits(cho)
    bits += POS_CHO + cho_bits
    jung_bits = get_vowel_bits(jung)
    bits += POS_JUNG + jung_bits
    if jong:
        jong_bits = get_consonant_bits(jong)
        bits += POS_JONG + jong_bits
    return bits


def encode_text(text):
    """한글 텍스트를 GLIM 비트열로 인코딩"""
    result = []
    for char in text:
        if '가' <= char <= '힣':
            bits = encode_syllable(char)
            if bits:
                result.append((char, bits))
        else:
            result.append((char, None))
    return result


# ============================================================
# 기호 표현 (사람이 읽기 쉬운 형태)
# ============================================================
def bits_to_symbolic(bits):
    """비트열을 1x/1y/0 기호로 변환"""
    symbols = []
    i = 0
    while i < len(bits):
        if bits[i] == '0':
            symbols.append('0')
            i += 1
        elif i + 1 < len(bits):
            pair = bits[i:i+2]
            if pair == '10':
                symbols.append('1x')
            elif pair == '11':
                symbols.append('1y')
            elif pair == '00':
                symbols.append('↑')
            elif pair == '01':
                symbols.append('↓')
            i += 2
        else:
            i += 1
    return ' '.join(symbols)


def format_syllable(char):
    """음절의 GLIM 인코딩을 보기 좋게 포맷"""
    result = decompose_syllable(char)
    if result is None:
        return None
    cho, jung, jong = result
    parts = []
    cho_bits = get_consonant_bits(cho)
    parts.append(f"  초성 {cho}: {bits_to_symbolic(cho_bits):25s} → {cho_bits}")
    jung_bits = get_vowel_bits(jung)
    parts.append(f"  중성 {jung}: {bits_to_symbolic(jung_bits):25s} → {jung_bits}")
    if jong:
        jong_bits = get_consonant_bits(jong)
        parts.append(f"  종성 {jong}: {bits_to_symbolic(jong_bits):25s} → {jong_bits}")
    return parts


# ============================================================
# 효율 분석
# ============================================================
def analyze(text):
    """GLIM vs Unicode 비교 분석"""
    encoded = encode_text(text)
    glim_bits = sum(len(bits) for _, bits in encoded if bits)
    unicode_bits = sum(24 for _, bits in encoded if bits)
    count = sum(1 for _, bits in encoded if bits)
    return glim_bits, unicode_bits, count


# ============================================================
# 메인
# ============================================================
if __name__ == '__main__':
    
    print("=" * 70)
    print("  GLIM (글림) Bit Encoding System")
    print("  한글 기하학적 비트 인코딩")
    print("=" * 70)
    
    # 자음 테이블
    print("\n[ 자음 비트 매핑 ]")
    print("-" * 50)
    for j in CHOSUNG_LIST:
        b = CONSONANT_BITS[j]
        print(f"  {j}  →  {bits_to_symbolic(b):25s}  bits: {b}")
    
    # 모음 테이블
    print("\n[ 모음 비트 매핑 ]")
    print("-" * 50)
    for j in JUNGSUNG_LIST:
        b = VOWEL_BITS[j]
        print(f"  {j}  →  {bits_to_symbolic(b):25s}  bits: {b}")
    
    # 인코딩 예시
    test_words = ['글림', '한글', '클로드', '처제', '부처', '세종', '천상천하유아독존']
    
    print("\n[ 인코딩 예시 ]")
    print("=" * 70)
    
    for word in test_words:
        print(f"\n  \"{word}\"")
        print(f"  {'─' * 60}")
        
        encoded = encode_text(word)
        full_bits = ""
        
        for char, bits in encoded:
            if bits:
                full_bits += bits
                parts = format_syllable(char)
                print(f"  [{char}]")
                for p in parts:
                    print(f"    {p}")
        
        glim_b, uni_b, cnt = analyze(word)
        print(f"  {'─' * 60}")
        print(f"  전체 비트열: {full_bits}")
        print(f"  GLIM: {glim_b} bits | Unicode: {uni_b} bits | 비율: {glim_b/uni_b:.1%}")
    
    # 가획 원리
    print("\n[ 가획 원리 — 비트로 보는 세종의 설계 ]")
    print("=" * 70)
    pairs = [
        ('ㄱ', 'ㅋ'), ('ㄴ', 'ㄷ'), ('ㄷ', 'ㅌ'),
        ('ㅅ', 'ㅈ'), ('ㅈ', 'ㅊ'),
    ]
    for base, derived in pairs:
        bb = CONSONANT_BITS[base]
        db = CONSONANT_BITS[derived]
        print(f"  {base} ({bits_to_symbolic(bb)}) → {derived} ({bits_to_symbolic(db)})")
    
    # 모음 조화 패리티
    print("\n[ 모음 조화 비트 패리티 ]")
    print("=" * 70)
    for label, vowels in [("양성", ['ㅏ','ㅗ']), ("음성", ['ㅓ','ㅜ'])]:
        print(f"  {label} 모음:")
        for v in vowels:
            b = VOWEL_BITS[v]
            p = b.count('1') % 2
            print(f"    {v} = {b}  1의 개수: {b.count('1')}  패리티: {p}")
    
    print("\n" + "=" * 70)
    print("  GLIM: 비트가 구조다. 번호표가 아니라 설계도.")
    print("=" * 70)
