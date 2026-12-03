/*
 * GLIM Bit-Native Engine — C 테스트
 * gcc -O2 -o glim_test glim_test.c
 */

#include <stdio.h>
#include <string.h>
#include <time.h>
#include "glim.h"

/* UTF-8 → 유니코드 코드포인트 디코딩 */
static int utf8_decode(const unsigned char *s, uint32_t *cp)
{
    if (s[0] < 0x80) {
        *cp = s[0];
        return 1;
    } else if ((s[0] & 0xE0) == 0xC0) {
        *cp = ((s[0] & 0x1F) << 6) | (s[1] & 0x3F);
        return 2;
    } else if ((s[0] & 0xF0) == 0xE0) {
        *cp = ((s[0] & 0x0F) << 12) | ((s[1] & 0x3F) << 6) | (s[2] & 0x3F);
        return 3;
    } else if ((s[0] & 0xF8) == 0xF0) {
        *cp = ((s[0] & 0x07) << 18) | ((s[1] & 0x3F) << 12) |
              ((s[2] & 0x3F) << 6) | (s[3] & 0x3F);
        return 4;
    }
    return 1;
}

/* 비트열 출력 */
static void print_bits(uint64_t bits, int len)
{
    for (int i = len - 1; i >= 0; i--)
        putchar((bits >> i) & 1 ? '1' : '0');
}

/* 기호 출력 */
static void print_symbolic(uint64_t bits, int len)
{
    int pos = len - 1;
    int first = 1;
    while (pos >= 0) {
        if (!first) printf(" ");
        first = 0;
        if (((bits >> pos) & 1) == 0) {
            printf("0");
            pos--;
        } else if (pos >= 1) {
            int pair = (bits >> (pos - 1)) & 0x3;
            printf("%s", pair == 0x2 ? "1x" : "1y");
            pos -= 2;
        } else {
            printf("1");
            pos--;
        }
    }
}

/* ═══════════════════════════════════════════ */
/*  테스트                                     */
/* ═══════════════════════════════════════════ */

static void test_encoding(void)
{
    printf("============================================================\n");
    printf("  1. GLIM C 인코딩\n");
    printf("============================================================\n\n");

    /* 한글 단어 (UTF-8) */
    const char *words[] = {
        "\xEA\xB8\x80\xEB\xA6\xBC",             /* 글림 */
        "\xED\x95\x9C\xEA\xB8\x80",             /* 한글 */
        "\xEC\x84\xB8\xEC\xA2\x85",             /* 세종 */
    };
    const char *labels[] = {"글림", "한글", "세종"};

    for (int w = 0; w < 3; w++) {
        printf("  \"%s\"\n", labels[w]);
        const unsigned char *p = (const unsigned char *)words[w];
        int total_glim = 0, total_uni = 0;

        while (*p) {
            uint32_t cp;
            int bytes = utf8_decode(p, &cp);

            if (cp >= 0xAC00 && cp <= 0xD7A3) {
                GlimBits gb = glim_encode(cp);

                int cho, jung, jong;
                glim_decompose(cp, &cho, &jung, &jong);

                printf("    [U+%04X] ", cp);
                printf("bits=");
                print_bits(gb.bits, gb.len);
                printf("  (%d bit)  ", gb.len);
                print_symbolic(gb.bits, gb.len);
                printf("\n");
                printf("             int=%llu\n", (unsigned long long)gb.bits);

                total_glim += gb.len;
                total_uni += 16;
            }
            p += bytes;
        }
        printf("    GLIM: %d bit  Unicode: %d bit\n\n", total_glim, total_uni);
    }
}

static void test_xor_similarity(void)
{
    printf("============================================================\n");
    printf("  2. XOR 유사도 (CPU 1클럭 연산)\n");
    printf("============================================================\n\n");

    /* 음절 쌍 테스트 */
    struct { uint32_t a; uint32_t b; const char *desc; } pairs[] = {
        { 0xAC00, 0xCE74, "가-카 (가획)" },    /* 가, 카 */
        { 0xB098, 0xB2E4, "나-다 (가획)" },    /* 나, 다 */
        { 0xAC00, 0xB098, "가-나 (다른초성)" },/* 가, 나 */
        { 0xAC00, 0xAC70, "가-거 (다른모음)" },/* 가, 거 */
        { 0xD55C, 0xAE00, "한-글 (완전다름)" },/* 한, 글 */
    };

    printf("  %-14s %6s %8s  설명\n", "쌍", "해밍", "유사도");
    printf("  ────────────────────────────────────────\n");

    for (int i = 0; i < 5; i++) {
        GlimBits a = glim_encode(pairs[i].a);
        GlimBits b = glim_encode(pairs[i].b);
        int dist = glim_hamming(a, b);
        float sim = glim_similarity(a, b);
        printf("  %-14s %4d   %7.3f   %s\n",
               pairs[i].desc, dist, sim, "");
    }
    printf("\n");
}

static void test_benchmark(void)
{
    printf("============================================================\n");
    printf("  3. 벤치마크: C 네이티브 비트 연산\n");
    printf("============================================================\n\n");

    /* 테스트 음절: 가~힣 중 100개 샘플 */
    uint32_t test_chars[100];
    for (int i = 0; i < 100; i++)
        test_chars[i] = 0xAC00 + i * 111;  /* 균등 샘플링 */

    int n_iter = 1000000;

    /* 인코딩 벤치마크 */
    clock_t start = clock();
    volatile uint64_t sink = 0;
    for (int iter = 0; iter < n_iter; iter++) {
        for (int i = 0; i < 100; i++) {
            GlimBits gb = glim_encode(test_chars[i]);
            sink ^= gb.bits;  /* 최적화 방지 */
        }
    }
    clock_t end = clock();
    double encode_time = (double)(end - start) / CLOCKS_PER_SEC;

    printf("  인코딩: %d음절 x %d회 = %d회\n",
           100, n_iter, 100 * n_iter);
    printf("  소요시간: %.3f초\n", encode_time);
    printf("  초당 인코딩: %.0f회/초\n",
           (100.0 * n_iter) / encode_time);

    /* XOR 비교 벤치마크 */
    GlimBits encoded[100];
    for (int i = 0; i < 100; i++)
        encoded[i] = glim_encode(test_chars[i]);

    start = clock();
    volatile int sink2 = 0;
    for (int iter = 0; iter < n_iter; iter++) {
        for (int i = 0; i < 99; i++) {
            int dist = glim_hamming(encoded[i], encoded[i+1]);
            sink2 ^= dist;
        }
    }
    end = clock();
    double compare_time = (double)(end - start) / CLOCKS_PER_SEC;

    printf("\n  XOR 비교: %d쌍 x %d회 = %d회\n",
           99, n_iter, 99 * n_iter);
    printf("  소요시간: %.3f초\n", compare_time);
    printf("  초당 비교: %.0f회/초\n",
           (99.0 * n_iter) / compare_time);

    printf("\n  (sink=%llu,%d)\n",
           (unsigned long long)sink, sink2);  /* 최적화 방지 출력 */
}

static void test_structure(void)
{
    printf("\n============================================================\n");
    printf("  4. 구조 확인: sizeof\n");
    printf("============================================================\n\n");

    printf("  GlimBits: %zu bytes (음절 하나)\n", sizeof(GlimBits));
    printf("  GlimWord: %zu bytes (단어 하나)\n", sizeof(GlimWord));
    printf("  uint64_t: %zu bytes\n", sizeof(uint64_t));
    printf("\n  음절 하나 = uint64_t + uint8_t = 비트 데이터 + 길이\n");
    printf("  XOR 비교 = CPU 정수 연산 1회\n");
}

int main(void)
{
    printf("\n");
    printf("  GLIM Bit-Native Engine (C)\n");
    printf("  한글이 곧 이진수다.\n");
    printf("  Created by JOHNKOOM + 루미\n\n");

    test_encoding();
    test_xor_similarity();
    test_benchmark();
    test_structure();

    printf("\n============================================================\n");
    printf("  결론: Python vs C\n");
    printf("============================================================\n");
    printf("\n  Python: 82만 음절 인코딩 ~0.7초\n");
    printf("  C:      1억 음절 인코딩 — 위 결과 참조\n");
    printf("\n  한글이 곧 숫자. 숫자는 CPU가 가장 잘 다룬다.\n\n");

    return 0;
}
