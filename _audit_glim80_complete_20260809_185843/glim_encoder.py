"""
GLIM Encoder
============

Canonical GLIM Hangul encoder.

This file used to expose the old v1 "flattened bitstring" encoding, which could
collide because cho/jung/jong payload bits were concatenated without explicit
boundaries. It is now upgraded to the collision-free v2 format:

    [cho_len:5][cho_slot:16][jung_len:4][jung_slot:10][jong_len:5][jong_slot:18]

Total: 58 bits per Hangul syllable.

The bit vocabulary itself is unchanged. What changed is the serialization rule:
we now store fixed slots plus length prefixes, so the encoding is 1:1 reversible
over all 11,172 Hangul syllables.
"""

X = "10"
Y = "11"
O = "0"

# Legacy position codes kept for compatibility with older readers.
POS_CHO = "00"
POS_JUNG = "01"
POS_JONG = "10"

DIR_UP = "00"
DIR_DOWN = "01"
DIR_LEFT = "10"
DIR_RIGHT = "11"


CONSONANT_BITS = {
    "ㄱ": X + Y,
    "ㄲ": X + Y + X + Y,
    "ㄴ": Y + X,
    "ㄷ": X + Y + X,
    "ㄸ": X + Y + X + X + Y + X,
    "ㄹ": X + Y + X + Y + X,
    "ㅁ": Y + X + Y + X,
    "ㅂ": Y + Y + X + X,
    "ㅃ": Y + Y + X + X + Y + Y + X + X,
    "ㅅ": Y + Y,
    "ㅆ": Y + Y + Y + Y,
    "ㅇ": O,
    "ㅈ": X + Y + Y,
    "ㅉ": X + Y + Y + X + Y + Y,
    "ㅊ": Y + X + Y + Y,
    "ㅋ": X + X + Y,
    "ㅌ": X + Y + X + X,
    "ㅍ": X + Y + Y + X,
    "ㅎ": Y + X + O,
}

COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}

VOWEL_BITS = {
    "ㅏ": Y + DIR_RIGHT,
    "ㅐ": Y + DIR_RIGHT + Y,
    "ㅑ": Y + DIR_RIGHT + Y + DIR_RIGHT,
    "ㅒ": Y + DIR_RIGHT + Y + DIR_RIGHT + Y,
    "ㅓ": Y + DIR_LEFT,
    "ㅔ": Y + DIR_LEFT + Y,
    "ㅕ": Y + DIR_LEFT + Y + DIR_LEFT,
    "ㅖ": Y + DIR_LEFT + Y + DIR_LEFT + Y,
    "ㅗ": X + DIR_UP,
    "ㅘ": X + DIR_UP + Y + DIR_RIGHT,
    "ㅙ": X + DIR_UP + Y + DIR_RIGHT + Y,
    "ㅚ": X + DIR_UP + Y,
    "ㅛ": X + DIR_UP + X + DIR_UP,
    "ㅜ": X + DIR_DOWN,
    "ㅝ": X + DIR_DOWN + Y + DIR_LEFT,
    "ㅞ": X + DIR_DOWN + Y + DIR_LEFT + Y,
    "ㅟ": X + DIR_DOWN + Y,
    "ㅠ": X + DIR_DOWN + X + DIR_DOWN,
    "ㅡ": X,
    "ㅢ": X + Y,
    "ㅣ": Y,
}

CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
    "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]

JONGSUNG_LIST = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]

CHO_SLOT_BITS = 16
JUNG_SLOT_BITS = 10
JONG_SLOT_BITS = 18

CHO_LEN_BITS = 5
JUNG_LEN_BITS = 4
JONG_LEN_BITS = 5

TOTAL_BITS = (
    CHO_LEN_BITS
    + CHO_SLOT_BITS
    + JUNG_LEN_BITS
    + JUNG_SLOT_BITS
    + JONG_LEN_BITS
    + JONG_SLOT_BITS
)

GLIM_FORMAT_VERSION = 2


def decompose_syllable(char):
    """Split a Hangul syllable into cho/jung/jong."""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def compose_syllable(cho, jung, jong=""):
    """Compose a Hangul syllable from cho/jung/jong."""
    cho_idx = CHOSUNG_LIST.index(cho)
    jung_idx = JUNGSUNG_LIST.index(jung)
    jong_idx = JONGSUNG_LIST.index(jong)
    return chr(0xAC00 + cho_idx * 21 * 28 + jung_idx * 28 + jong_idx)


def get_consonant_bits(jamo):
    """Return the GLIM bit payload for a consonant or compound jong."""
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return None


def get_vowel_bits(jamo):
    """Return the GLIM bit payload for a vowel."""
    return VOWEL_BITS.get(jamo)


def int_to_bits(value, width):
    """Convert an integer to a fixed-width bit string."""
    if value < 0 or value >= (1 << width):
        raise ValueError(f"value {value} does not fit in {width} bits")
    return format(value, f"0{width}b")


def bits_to_int(bits):
    """Convert a bit string to an integer."""
    return int(bits, 2) if bits else 0


def pad_slot(bits, slot_size):
    """Right-pad a payload with zeros to fill its slot."""
    if len(bits) > slot_size:
        raise ValueError(f"slot overflow: len={len(bits)} > slot={slot_size}")
    return bits.ljust(slot_size, "0")


def encode_syllable(char):
    """
    Encode a Hangul syllable into the collision-free GLIM v2 58-bit format.

    Layout:
        [cho_len:5][cho_slot:16][jung_len:4][jung_slot:10][jong_len:5][jong_slot:18]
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

    return (
        int_to_bits(len(cho_bits), CHO_LEN_BITS)
        + pad_slot(cho_bits, CHO_SLOT_BITS)
        + int_to_bits(len(jung_bits), JUNG_LEN_BITS)
        + pad_slot(jung_bits, JUNG_SLOT_BITS)
        + int_to_bits(len(jong_bits), JONG_LEN_BITS)
        + pad_slot(jong_bits, JONG_SLOT_BITS)
    )


def decode_syllable(bits):
    """Decode one canonical GLIM v2 58-bit payload into a Hangul syllable."""
    if len(bits) != TOTAL_BITS:
        raise ValueError(f"expected {TOTAL_BITS} bits, got {len(bits)}")
    if any(bit not in "01" for bit in bits):
        raise ValueError("invalid payload: expected only binary digits")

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
        raise ValueError("invalid payload: cho/jung length cannot be zero")
    if cho_len > CHO_SLOT_BITS or jung_len > JUNG_SLOT_BITS or jong_len > JONG_SLOT_BITS:
        raise ValueError("invalid payload: length prefix exceeds slot size")
    if (
        "1" in cho_slot[cho_len:]
        or "1" in jung_slot[jung_len:]
        or "1" in jong_slot[jong_len:]
    ):
        raise ValueError("invalid payload: non-zero bits after declared payload length")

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
    """Encode every Hangul syllable in a text using GLIM v2."""
    result = []
    for char in text:
        if "가" <= char <= "힣":
            result.append((char, encode_syllable(char)))
        else:
            result.append((char, None))
    return result


def bits_to_symbolic(bits):
    """Render GLIM bit payloads into a symbolic 1x/1y/dir form."""
    symbols = []
    i = 0
    while i < len(bits):
        if bits[i] == "0":
            symbols.append("0")
            i += 1
        elif i + 1 < len(bits):
            pair = bits[i:i + 2]
            if pair == "10":
                symbols.append("1x")
            elif pair == "11":
                symbols.append("1y")
            elif pair == "00":
                symbols.append("U")
            elif pair == "01":
                symbols.append("D")
            i += 2
        else:
            i += 1
    return " ".join(symbols)


def format_syllable(char):
    """Pretty-print the v2 slot layout for a syllable."""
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

    return [
        f"  초성 {cho}: len={cho_len:2d} | slot={cho_slot}",
        f"  중성 {jung}: len={jung_len:2d} | slot={jung_slot}",
        f"  종성 {jong or 'EMPTY'}: len={jong_len:2d} | slot={jong_slot}",
        f"  총 {TOTAL_BITS}비트",
    ]


def analyze(text):
    """Compare GLIM v2 bit length against 24-bit Unicode storage."""
    encoded = encode_text(text)
    glim_bits = sum(len(bits) for _, bits in encoded if bits)
    unicode_bits = sum(24 for _, bits in encoded if bits)
    count = sum(1 for _, bits in encoded if bits)
    return glim_bits, unicode_bits, count


def verify_uniqueness():
    """Exhaustively verify 1:1 reversibility over all 11,172 Hangul syllables."""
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


# Explicit aliases in case other scripts already use the encoder2 naming.
encode_syllable_glim2 = encode_syllable
decode_syllable_glim2 = decode_syllable


if __name__ == "__main__":
    print("=" * 72)
    print("  GLIM Encoder")
    print("  collision-free v2 serializer (58-bit reversible format)")
    print("=" * 72)

    print("\n[ Format ]")
    print(f"  초성: len {CHO_LEN_BITS} + slot {CHO_SLOT_BITS}")
    print(f"  중성: len {JUNG_LEN_BITS} + slot {JUNG_SLOT_BITS}")
    print(f"  종성: len {JONG_LEN_BITS} + slot {JONG_SLOT_BITS}")
    print(f"  총합: {TOTAL_BITS} bits")

    print("\n[ Samples ]")
    for sample in ["가", "각", "갸", "꺄", "봄", "힣"]:
        print(f"\n{sample} -> {encode_syllable(sample)}")
        for line in format_syllable(sample):
            print(line)

    report = verify_uniqueness()
    print("\n[ 11,172 전수 검증 ]")
    print(f"  total syllables      : {report['total']}")
    print(f"  unique encodings     : {report['unique']}")
    print(f"  collision count      : {report['collision_count']}")
    print(f"  decode failure count : {report['decode_failure_count']}")

    if report["collision_count"] == 0 and report["decode_failure_count"] == 0:
        print("\nOK: GLIM v2 is 1:1 reversible over all 11,172 Hangul syllables.")
    else:
        print("\nWARN: collisions or decode failures remain. Inspect the report.")
