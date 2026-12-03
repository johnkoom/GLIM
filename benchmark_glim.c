#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <time.h>
#include "glim.h"

// UTF-8 -> 유니코드(UTF-32) 코드포인트 변환기
uint32_t utf8_to_codepoint(const unsigned char *utf8, int *bytes_read) {
    unsigned char c = utf8[0];
    if (c >= 0xE0 && c <= 0xEF) { 
        uint32_t cp = ((utf8[0] & 0x0F) << 12) |
                      ((utf8[1] & 0x3F) << 6) |
                      (utf8[2] & 0x3F);
        *bytes_read = 3;
        return cp;
    } else if (c >= 0xC0 && c <= 0xDF) {
        uint32_t cp = ((utf8[0] & 0x1F) << 6) |
                      (utf8[1] & 0x3F);
        *bytes_read = 2;
        return cp;
    } else if (c >= 0xF0 && c <= 0xF7) {
        uint32_t cp = ((utf8[0] & 0x07) << 18) |
                      ((utf8[1] & 0x3F) << 12) |
                      ((utf8[2] & 0x3F) << 6) |
                      (utf8[3] & 0x3F);
        *bytes_read = 4;
        return cp;
    }
    *bytes_read = 1;
    return c;
}

int main(void) {
    const char* filename = "korean_corpus.txt";
    FILE* fp = fopen(filename, "rb");

    if (!fp) {
        printf("[에러] %s 파일을 열 수 없습니다.\n", filename);
        return 1;
    }

    // 파일 사이즈 측정
    fseek(fp, 0, SEEK_END);
    long file_size = ftell(fp);
    fseek(fp, 0, SEEK_SET);

    printf("========================================================\n");
    printf("   GLIM (글림) 대규모 텍스트 인코딩 벤치마크 (C 언어)\n");
    printf("========================================================\n");
    printf("▶ 대상 파일: %s\n", filename);
    printf("▶ 파일 크기: %.2f MB\n", (double)file_size / (1024 * 1024));

    // 파일 전체를 메모리로 로드 (속도 측정을 위해 I/O 오버헤드 최소화)
    printf("▶ 메모리에 파일을 로드하는 중...\n");
    unsigned char* buffer = (unsigned char*)malloc(file_size + 1);
    if (!buffer) {
        printf("[에러] 메모리 할당 실패 (%ld 바이트)\n", file_size);
        fclose(fp);
        return 1;
    }

    size_t read_bytes = fread(buffer, 1, file_size, fp);
    buffer[read_bytes] = '\0';
    fclose(fp);
    printf("▶ 로드 완료!\n\n");

    // ==========================================
    // 벤치마크 시작
    // ==========================================
    printf("[벤치마크 시작] GLIM 비트-네이티브 인코딩...\n");

    clock_t start_time = clock();

    size_t offset = 0;
    long total_syllables = 0;    // 처리한 총 한글 음절 수
    long total_chars = 0;        // 유효한 전체 문자 수 (알파벳, 공백 등 포함)
    long total_bits = 0;         // GLIM으로 인코딩된 총 비트 수
    
    // 단순 무결성 검증을 위해 임의의 결과를 담을 변수 (컴파일러 최적화 방지용)
    volatile uint64_t dummy_sum = 0; 

    while (offset < read_bytes) {
        int bytes_per_char = 0;
        uint32_t cp = utf8_to_codepoint(buffer + offset, &bytes_per_char);

        if (bytes_per_char == 0) break; // 에러 방지

        // 한글 음절(가~힣)인 경우만 GLIM 인코딩 수행
        if (cp >= 0xAC00 && cp <= 0xD7A3) {
            GlimBits encoded = glim_encode(cp);
            
            // 더미 연산 (실제로 레지스터를 사용하도록 강제하여 컴파일러가 루프를 날려버리는 것을 방지)
            dummy_sum ^= encoded.bits;
            total_bits += encoded.len;
            total_syllables++;
        }
        
        total_chars++;
        offset += bytes_per_char;
    }

    clock_t end_time = clock();
    double cpu_time_used = ((double) (end_time - start_time)) / CLOCKS_PER_SEC;

    // ==========================================
    // 벤치마크 결과 출력
    // ==========================================
    printf("========================================================\n");
    printf("                      벤치마크 결과                     \n");
    printf("========================================================\n");
    printf("▶ 총 소요 시간      : %.4f 초\n", cpu_time_used);
    printf("▶ 처리한 한글 음절  : %ld 자\n", total_syllables);
    printf("▶ 총 인코딩 비트 수 : %ld Bits (%.2f MB)\n", total_bits, (double)total_bits / 8 / 1024 / 1024);
    
    if (cpu_time_used > 0) {
        double chars_per_sec = (double)total_syllables / cpu_time_used;
        printf("\n🔥 [초당 처리 속도]  : %.2f 음절 / 초 (Syllables/sec)\n", chars_per_sec);
        printf("🔥 [데이터 처리량]   : %.2f MB / 초\n", ((double)file_size / (1024 * 1024)) / cpu_time_used);
    }
    
    printf("\n[통계 분석]\n");
    printf("- 1음절당 평균 소요 비트 : %.2f bits/음절\n", (double)total_bits / total_syllables);
    printf("========================================================\n");

    free(buffer);
    return 0;
}
