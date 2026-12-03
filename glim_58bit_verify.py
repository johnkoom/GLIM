# -*- coding: utf-8 -*-
"""
GLIM 58비트 부호화/복호화 전수 검증 (특허 명세서 섹션 9 근거)
- v34 인코더(encode_syllable_58bit)의 대응표/슬롯/로직을 그대로 사용
- 디코더는 영역별 역대응표로 구현
- U+AC00 ~ U+D7A3 (11,172자) 전수 검증
"""
import datetime
import sys

# ── v34 GLIM_34_COLAB.py에서 그대로 가져온 정의 ───────────────────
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

def _int2b(n, w): return format(n, f'0{w}b')
def _pad(s, w): return s.ljust(w, '0')

def _jong_bits(jong):
    if jong == '': return ''
    if jong in CONSONANT_BITS: return CONSONANT_BITS[jong]
    if jong in COMPOUND_JONG_BITS: return COMPOUND_JONG_BITS[jong]
    return None

def encode(char):
    code = ord(char) - 0xAC00
    cho_i = code // (21*28)
    jung_i = (code % (21*28)) // 28
    jong_i = code % 28
    cb  = CONSONANT_BITS[CHOSUNG_LIST[cho_i]]
    jb  = VOWEL_BITS[JUNGSUNG_LIST[jung_i]]
    jjb = _jong_bits(JONGSUNG_LIST[jong_i])
    return (_int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT) +
            _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT) +
            _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT))

# ── 영역별 역대응표 ───────────────────────────────────────────────
CHO_REV  = {v: k for k, v in CONSONANT_BITS.items()}      # 초성 19
JUNG_REV = {v: k for k, v in VOWEL_BITS.items()}          # 중성 21
JONG_REV = {}                                             # 종성 27 (단일+복합)
for _j in JONGSUNG_LIST[1:]:
    JONG_REV[_jong_bits(_j)] = _j

def decode(bits):
    if len(bits) != TOTAL_BITS or any(bit not in '01' for bit in bits):
        return None
    cho_len  = int(bits[0:5], 2)
    cho_slot = bits[5:21]
    jung_len = int(bits[21:25], 2)
    jung_slot= bits[25:35]
    jong_len = int(bits[35:40], 2)
    jong_slot= bits[40:58]
    # 유효성 검증
    if cho_len == 0 or jung_len == 0: return None
    if cho_len > CHO_SLOT or jung_len > JUNG_SLOT or jong_len > JONG_SLOT: return None
    if (
        '1' in cho_slot[cho_len:]
        or '1' in jung_slot[jung_len:]
        or '1' in jong_slot[jong_len:]
    ):
        return None
    cb, jb, jjb = cho_slot[:cho_len], jung_slot[:jung_len], jong_slot[:jong_len]
    if cb not in CHO_REV or jb not in JUNG_REV: return None
    cho, jung = CHO_REV[cb], JUNG_REV[jb]
    if jong_len == 0:
        jong = ''
    else:
        if jjb not in JONG_REV: return None
        jong = JONG_REV[jjb]
    code = (CHOSUNG_LIST.index(cho)*21 + JUNGSUNG_LIST.index(jung))*28 + JONGSUNG_LIST.index(jong) + 0xAC00
    return chr(code)

# ── 검증 ──────────────────────────────────────────────────────────
def run():
    out = []
    def log(s=''):
        out.append(s); print(s)

    log(f"검증일: {datetime.date.today().isoformat()}")
    log(f"대상: U+AC00 ~ U+D7A3, 총 {0xD7A3-0xAC00+1}자")
    log(f"프레임 길이: {TOTAL_BITS}비트")
    log("=" * 50)

    # 역대응표 무결성(값 중복으로 항목이 줄지 않았는지)
    log(f"[역대응표] 초성 {len(CHO_REV)}/19, 중성 {len(JUNG_REV)}/21, 종성 {len(JONG_REV)}/27")

    enc_map = {}
    collisions = []
    fails = []
    over = []
    max_cho = max_jung = max_jong = 0

    for code in range(0xAC00, 0xD7A3+1):
        ch = chr(code)
        bits = encode(ch)
        if len(bits) != TOTAL_BITS:
            fails.append((ch, f"len={len(bits)}")); continue
        # payload 길이(저장영역 내 실제값)
        cl = int(bits[0:5],2); jl = int(bits[21:25],2); kl = int(bits[35:40],2)
        max_cho, max_jung, max_jong = max(max_cho,cl), max(max_jung,jl), max(max_jong,kl)
        if cl > CHO_SLOT or jl > JUNG_SLOT or kl > JONG_SLOT:
            over.append((ch, cl, jl, kl))
        # 충돌
        if bits in enc_map:
            collisions.append((ch, enc_map[bits]))
        else:
            enc_map[bits] = ch
        # 왕복
        if decode(bits) != ch:
            fails.append((ch, decode(bits)))

    n = 0xD7A3-0xAC00+1
    log(f"고유 부호 수: {len(enc_map)}")
    log(f"충돌 수: {len(collisions)}")
    log(f"복호 실패 수: {len(fails)}")
    log(f"초성 최대 길이: {max_cho}")
    log(f"중성 최대 길이: {max_jung}")
    log(f"종성 최대 길이: {max_jong}")
    log(f"길이 초과(슬롯>정의) 수: {len(over)}")
    log("=" * 50)

    # 예시 검산 (명세서 섹션 8 표 → 전체 58비트)
    expected = {
        '가': "00100"+"1011000000000000"+"0100"+"1111000000"+"00000"+"000000000000000000",
        '각': "00100"+"1011000000000000"+"0100"+"1111000000"+"00100"+"101100000000000000",
        '봄': "01000"+"1111101000000000"+"0100"+"1000000000"+"01000"+"111011100000000000",
        '힣': "00101"+"1110000000000000"+"0010"+"1100000000"+"00101"+"111000000000000000",
    }
    log("[예시 검산]")
    ex_ok = True
    for ch, exp in expected.items():
        got = encode(ch)
        ok = (got == exp) and (decode(got) == ch)
        ex_ok = ex_ok and ok
        log(f"  '{ch}': encode {'일치' if got==exp else '불일치'}, 왕복 {'OK' if decode(got)==ch else 'FAIL'}")
        if got != exp:
            log(f"     기대: {exp}")
            log(f"     실제: {got}")

    # 동일 비트열 충돌 해소 (ㅅ=ㅏ=1111)
    log("[동일 비트열 해소] ㅅ(초성)=ㅏ(중성)=1111")
    log(f"  CONSONANT['ㅅ']={CONSONANT_BITS['ㅅ']}, VOWEL['ㅏ']={VOWEL_BITS['ㅏ']}")
    for w in ['사','산','아','악']:
        log(f"  '{w}' 왕복: {'OK' if decode(encode(w))==w else 'FAIL'}")

    # 선언 길이 뒤 패딩은 모두 0이어야 정규형 GLIM58이다.
    canonical = encode('가')
    padding_mutations = []
    for index in (20, 34, 57):
        mutated = canonical[:index] + '1' + canonical[index + 1:]
        padding_mutations.append(decode(mutated) is None)
    log(f"[정규 패딩 거부] {sum(padding_mutations)}/{len(padding_mutations)}")
    nonbinary = canonical[:57] + '2'
    nonbinary_rejected = decode(nonbinary) is None
    log(f"[비이진 입력 거부] {'PASS' if nonbinary_rejected else 'FAIL'}")

    log("=" * 50)
    verdict = (len(enc_map)==n and len(collisions)==0 and len(fails)==0
               and len(over)==0 and ex_ok and all(padding_mutations)
               and nonbinary_rejected)
    log(f"종합 판정: {'전수 통과 (PASS)' if verdict else '실패 (FAIL)'}")

    fname = f"glim_58bit_verification_{datetime.date.today().isoformat()}.txt"
    with open(fname, 'w', encoding='utf-8') as f:
        f.write("\n".join(out) + "\n")
    print(f"\n[로그 저장] {fname}")
    return 0 if verdict else 1

if __name__ == "__main__":
    sys.exit(run())
