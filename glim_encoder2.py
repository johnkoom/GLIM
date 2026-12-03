"""
GLIM Encoder v2
===============

v1의 핵심 자모 비트 정의는 유지하되, 직렬화 포맷만 바꿔서
11,172자 완성형 한글 전체에서 1:1 reversible encoding을 보장하는 버전.

왜 v2가 필요한가:
- v1은 위치 코드/방향 비트/본문 비트가 모두 같은 0/1 평면 위에 있고,
  경계 구분 없이 이어붙여서 raw flattened bitstring 충돌이 발생했다.
- v2는 이 문제를 고치기 위해 "고정 슬롯 + 길이 prefix"를 사용한다.

포맷:
- 초성 길이 5비트 + 초성 슬롯 16비트
- 중성 길이 4비트 + 중성 슬롯 10비트
- 종성 길이 5비트 + 종성 슬롯 18비트
- 총 58비트

의도:
- 모델용 spike/channel 표현은 그대로 둘 수 있다.
- 저장/전송/특허용 raw encoder는 v2를 쓰면 된다.
"""


# ============================================================
# 비트 원소 정의
# ============================================================
X = "10"     # 1x: 수평 획
Y = "11"     # 1y: 수직 획
O = "0"      # 0:  ㅇ (비어있음)

DIR_UP = "00"
DIR_DOWN = "01"
DIR_LEFT = "10"
DIR_RIGHT = "11"


# ============================================================
# 자음/모음 비트 매핑
# ============================================================
CONSONANT_BITS = {
    'ㄱ': X + Y,
    'ㄲ': X + Y + X + Y,
    'ㄴ': Y + X,
    'ㄷ': X + Y + X,
    'ㄸ': X + Y + X + X + Y + X,
    'ㄹ': X + Y + X + Y + X,
    'ㅁ': Y + X + Y + X,
    'ㅂ': Y + Y + X + X,
    'ㅃ': Y + Y + X + X + Y + Y + X + X,
    'ㅅ': Y + Y,
    'ㅆ': Y + Y + Y + Y,
    'ㅇ': O,
    'ㅈ': X + Y + Y,
    'ㅉ': X + Y + Y + X + Y + Y,
    'ㅊ': Y + X + Y + Y,
    'ㅋ': X + X + Y,
    'ㅌ': X + Y + X + X,
    'ㅍ': X + Y + Y + X,
    'ㅎ': Y + X + O,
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

VOWEL_BITS = {
    'ㅏ': Y + DIR_RIGHT,
    'ㅐ': Y + DIR_RIGHT + Y,
    'ㅑ': Y + DIR_RIGHT + Y + DIR_RIGHT,
    'ㅒ': Y + DIR_RIGHT + Y + DIR_RIGHT + Y,
    'ㅓ': Y + DIR_LEFT,
    'ㅔ': Y + DIR_LEFT + Y,
    'ㅕ': Y + DIR_LEFT + Y + DIR_LEFT,
    'ㅖ': Y + DIR_LEFT + Y + DIR_LEFT + Y,
    'ㅗ': X + DIR_UP,
    'ㅘ': X + DIR_UP + Y + DIR_RIGHT,
    'ㅙ': X + DIR_UP + Y + DIR_RIGHT + Y,
    'ㅚ': X + DIR_UP + Y,
    'ㅛ': X + DIR_UP + X + DIR_UP,
    'ㅜ': X + DIR_DOWN,
    'ㅝ': X + DIR_DOWN + Y + DIR_LEFT,
    'ㅞ': X + DIR_DOWN + Y + DIR_LEFT + Y,
    'ㅟ': X + DIR_DOWN + Y,
    'ㅠ': X + DIR_DOWN + X + DIR_DOWN,
    'ㅡ': X,
    'ㅢ': X + Y,
    'ㅣ': Y,
}


# ============================================================
# 유니코드 한글 분해
# ============================================================
CHOSUNG_LIST = [
    'ㄱ', 'ㄲ', 'ㄴ', 'ㄷ', 'ㄸ', 'ㄹ', 'ㅁ', 'ㅂ', 'ㅃ',
    'ㅅ', 'ㅆ', 'ㅇ', 'ㅈ', 'ㅉ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'
]

JUNGSUNG_LIST = [
    'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅗ', 'ㅘ',
    'ㅙ', 'ㅚ', 'ㅛ', 'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ', 'ㅡ', 'ㅢ', 'ㅣ'
]

JONGSUNG_LIST = [
    '', 'ㄱ', 'ㄲ', 'ㄳ', 'ㄴ', 'ㄵ', 'ㄶ', 'ㄷ', 'ㄹ', 'ㄺ',
    'ㄻ', 'ㄼ', 'ㄽ', 'ㄾ', 'ㄿ', 'ㅀ', 'ㅁ', 'ㅂ', 'ㅄ', 'ㅅ',
    'ㅆ', 'ㅇ', 'ㅈ', 'ㅊ', 'ㅋ', 'ㅌ', 'ㅍ', 'ㅎ'
]


# ============================================================
# v2 포맷 정의
# ============================================================
CHO_SLOT_BITS = 16
JUNG_SLOT_BITS = 10
JONG_SLOT_BITS = 18

CHO_LEN_BITS = 5
JUNG_LEN_BITS = 4
JONG_LEN_BITS = 5

TOTAL_BITS = CHO_LEN_BITS + CHO_SLOT_BITS + JUNG_LEN_BITS + JUNG_SLOT_BITS + JONG_LEN_BITS + JONG_SLOT_BITS


# ============================================================
# 기본 유틸
# ============================================================
def decompose_syllable(char):
    """한글 음절을 초성, 중성, 종성으로 분해"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def compose_syllable(cho, jung, jong=""):
    """초성, 중성, 종성으로 한글 음절 조합"""
    cho_idx = CHOSUNG_LIST.index(cho)
    jung_idx = JUNGSUNG_LIST.index(jung)
    jong_idx = JONGSUNG_LIST.index(jong)
    return chr(0xAC00 + cho_idx * 21 * 28 + jung_idx * 28 + jong_idx)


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


def int_to_bits(value, width):
    """정수를 고정폭 비트 문자열로 변환"""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} does not fit in {width} bits")
    return format(value, f"0{width}b")


def bits_to_int(bits):
    """고정폭 비트 문자열을 정수로 변환"""
    return int(bits, 2) if bits else 0


def pad_slot(bits, slot_size):
    """본문 비트를 슬롯 크기에 맞춰 오른쪽 0 패딩"""
    if len(bits) > slot_size:
        raise ValueError(f"slot overflow: len={len(bits)} > slot={slot_size}")
    return bits.ljust(slot_size, '0')


# ============================================================
# v2 인코딩 / 디코딩
# ============================================================
def encode_syllable(char):
    """
    한글 음절 하나를 GLIM v2 포맷으로 인코딩

    포맷:
    [초성길이5][초성16][중성길이4][중성10][종성길이5][종성18]
    """
    result = decompose_syllable(char)
    if result is None:
        return None

    cho, jung, jong = result
    cho_bits = get_consonant_bits(cho)
    jung_bits = get_vowel_bits(jung)
    jong_bits = get_consonant_bits(jong) if jong else ""

    if cho_bits is None or jung_bits is None:
        raise ValueError(f"invalid jamo mapping for {char}")

    encoded = (
        int_to_bits(len(cho_bits), CHO_LEN_BITS) +
        pad_slot(cho_bits, CHO_SLOT_BITS) +
        int_to_bits(len(jung_bits), JUNG_LEN_BITS) +
        pad_slot(jung_bits, JUNG_SLOT_BITS) +
        int_to_bits(len(jong_bits), JONG_LEN_BITS) +
        pad_slot(jong_bits, JONG_SLOT_BITS)
    )
    return encoded


def decode_syllable(bits):
    """정규형 GLIM v2 비트열 하나를 한글 음절로 복원"""
    if len(bits) != TOTAL_BITS:
        raise ValueError(f"expected {TOTAL_BITS} bits, got {len(bits)}")
    if any(bit not in '01' for bit in bits):
        raise ValueError("invalid v2 payload: expected only binary digits")

    offset = 0

    cho_len = bits_to_int(bits[offset:offset + CHO_LEN_BITS])
    offset += CHO_LEN_BITS
    cho_slot = bits[offset:offset + CHO_SLOT_BITS]
    offset += CHO_SLOT_BITS

    jung_len = bits_to_int(bits[offset:offset + JUNG_LEN_BITS])
    offset += JUNG_LEN_BITS
    jung_slot = bits[offset:offset + JUNG_SLOT_BITS]
    offset += JUNG_SLOT_BITS

    jong_len = bits_to_int(bits[offset:offset + JONG_LEN_BITS])
    offset += JONG_LEN_BITS
    jong_slot = bits[offset:offset + JONG_SLOT_BITS]

    if cho_len == 0 or jung_len == 0:
        raise ValueError("invalid v2 payload: cho/jung length cannot be zero")

    if cho_len > CHO_SLOT_BITS or jung_len > JUNG_SLOT_BITS or jong_len > JONG_SLOT_BITS:
        raise ValueError("invalid v2 payload: length prefix exceeds slot size")
    if (
        '1' in cho_slot[cho_len:]
        or '1' in jung_slot[jung_len:]
        or '1' in jong_slot[jong_len:]
    ):
        raise ValueError("invalid v2 payload: non-zero bits after declared payload length")

    cho_bits = cho_slot[:cho_len]
    jung_bits = jung_slot[:jung_len]
    jong_bits = jong_slot[:jong_len]

    rev_cho = {get_consonant_bits(j): j for j in CHOSUNG_LIST}
    rev_jung = {get_vowel_bits(j): j for j in JUNGSUNG_LIST}
    rev_jong = {"": ""}
    for j in JONGSUNG_LIST[1:]:
        rev_jong[get_consonant_bits(j)] = j

    if cho_bits not in rev_cho:
        raise ValueError(f"unknown cho bits: {cho_bits}")
    if jung_bits not in rev_jung:
        raise ValueError(f"unknown jung bits: {jung_bits}")
    if jong_bits not in rev_jong:
        raise ValueError(f"unknown jong bits: {jong_bits}")

    return compose_syllable(rev_cho[cho_bits], rev_jung[jung_bits], rev_jong[jong_bits])


def encode_text(text):
    """한글 텍스트를 GLIM v2 비트열로 인코딩"""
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
# 표시 / 분석 유틸
# ============================================================
def bits_to_symbolic(bits):
    """본문 비트열을 1x/1y/0/방향 기호로 변환"""
    symbols = []
    i = 0
    while i < len(bits):
        if bits[i] == '0':
            symbols.append('0')
            i += 1
        elif i + 1 < len(bits):
            pair = bits[i:i + 2]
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
    """음절의 GLIM v2 인코딩을 사람이 읽기 좋게 포맷"""
    encoded = encode_syllable(char)
    if encoded is None:
        return None

    cho, jung, jong = decompose_syllable(char)

    offset = 0
    cho_len = bits_to_int(encoded[offset:offset + CHO_LEN_BITS])
    offset += CHO_LEN_BITS
    cho_slot = encoded[offset:offset + CHO_SLOT_BITS]
    offset += CHO_SLOT_BITS

    jung_len = bits_to_int(encoded[offset:offset + JUNG_LEN_BITS])
    offset += JUNG_LEN_BITS
    jung_slot = encoded[offset:offset + JUNG_SLOT_BITS]
    offset += JUNG_SLOT_BITS

    jong_len = bits_to_int(encoded[offset:offset + JONG_LEN_BITS])
    offset += JONG_LEN_BITS
    jong_slot = encoded[offset:offset + JONG_SLOT_BITS]

    parts = []
    parts.append(f"  초성 {cho}: len={cho_len:2d} | slot={cho_slot}")
    parts.append(f"  중성 {jung}: len={jung_len:2d} | slot={jung_slot}")
    parts.append(f"  종성 {jong or 'EMPTY'}: len={jong_len:2d} | slot={jong_slot}")
    parts.append(f"  총 {TOTAL_BITS}비트")
    return parts


def analyze(text):
    """GLIM v2 vs Unicode 길이 비교"""
    encoded = encode_text(text)
    glim_bits = sum(len(bits) for _, bits in encoded if bits)
    unicode_bits = sum(24 for _, bits in encoded if bits)
    count = sum(1 for _, bits in encoded if bits)
    return glim_bits, unicode_bits, count


def verify_uniqueness():
    """가~힣 11,172자 전수 기준 유일성/복호화 검사"""
    seen = {}
    collisions = []
    decode_failures = []

    for code in range(0xAC00, 0xD7A4):
        ch = chr(code)
        bits = encode_syllable(ch)

        if bits in seen:
            collisions.append((bits, seen[bits], ch))
        else:
            seen[bits] = ch

        decoded = decode_syllable(bits)
        if decoded != ch:
            decode_failures.append((ch, decoded, bits))

    return {
        "total": 0xD7A4 - 0xAC00,
        "unique": len(seen),
        "collision_count": len(collisions),
        "decode_failure_count": len(decode_failures),
        "collisions": collisions,
        "decode_failures": decode_failures,
    }


# ============================================================
# 메인
# ============================================================
if __name__ == '__main__':
    print("=" * 72)
    print("  GLIM Encoder v2")
    print("  고정 슬롯 + 길이 prefix 기반 reversible 포맷")
    print("=" * 72)

    print("\n[ 포맷 ]")
    print(f"  초성: len {CHO_LEN_BITS} + slot {CHO_SLOT_BITS}")
    print(f"  중성: len {JUNG_LEN_BITS} + slot {JUNG_SLOT_BITS}")
    print(f"  종성: len {JONG_LEN_BITS} + slot {JONG_SLOT_BITS}")
    print(f"  총합: {TOTAL_BITS} bits")

    print("\n[ 샘플 ]")
    for sample in ['가', '강', '걱', '김', '꽗', '힣']:
        print(f"\n{sample} → {encode_syllable(sample)}")
        for line in format_syllable(sample):
            print(line)

    report = verify_uniqueness()

    print("\n[ 11,172자 전수 검사 ]")
    print(f"  total syllables       : {report['total']}")
    print(f"  unique encodings      : {report['unique']}")
    print(f"  collision count       : {report['collision_count']}")
    print(f"  decode failure count  : {report['decode_failure_count']}")

    if report['collision_count'] == 0 and report['decode_failure_count'] == 0:
        print("\nOK: GLIM Encoder v2 is 1:1 reversible over all 11,172 Hangul syllables.")
    else:
        print("\n❌ v2 still has issues. inspect collisions / decode_failures.")
