#!/usr/bin/env python3
"""
한국어 코퍼스 다운로드 + 전처리
목표: ~100MB 순수 한글 텍스트
"""
import os
import re

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(OUT_DIR, "korean_corpus.txt")


def clean_text(text):
    """한글 + 공백 + 줄바꿈만 남기기"""
    # 한글, 공백, 줄바꿈만
    text = re.sub(r'[^\uAC00-\uD7A3\s]', '', text)
    # 다중 공백 정리
    text = re.sub(r'[ \t]+', ' ', text)
    # 다중 줄바꿈 정리
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def download_nsmc():
    """네이버 영화 리뷰 (~30MB)"""
    print("  [1/3] NSMC (네이버 영화 리뷰) 다운로드...")
    try:
        from datasets import load_dataset
        ds = load_dataset("nsmc", trust_remote_code=True)
        texts = []
        for split in ['train', 'test']:
            for row in ds[split]:
                if row.get('document'):
                    texts.append(row['document'])
        text = '\n'.join(texts)
        print(f"    → {len(texts):,}개 리뷰, {len(text.encode('utf-8'))/1024/1024:.1f}MB")
        return text
    except Exception as e:
        print(f"    → 실패: {e}")
        return ""


def download_kowiki():
    """한국어 위키피디아 요약 (~50-80MB)"""
    print("  [2/3] 한국어 위키피디아 다운로드...")
    try:
        from datasets import load_dataset
        ds = load_dataset("graelo/wikipedia", "20230901.ko",
                          split="train", trust_remote_code=True)
        texts = []
        size = 0
        target = 80 * 1024 * 1024  # 80MB 목표
        for row in ds:
            t = row.get('text', '')
            if t:
                texts.append(t)
                size += len(t.encode('utf-8'))
                if size >= target:
                    break
        text = '\n\n'.join(texts)
        print(f"    → {len(texts):,}개 문서, {len(text.encode('utf-8'))/1024/1024:.1f}MB")
        return text
    except Exception as e:
        print(f"    → 실패: {e}")
        return ""


def download_kornli():
    """한국어 자연어 추론 데이터 (~5MB)"""
    print("  [3/3] KorNLI (자연어 추론) 다운로드...")
    try:
        from datasets import load_dataset
        ds = load_dataset("kor_nli", "multi_nli",
                          trust_remote_code=True)
        texts = []
        for split in ds:
            for row in ds[split]:
                if row.get('premise'):
                    texts.append(row['premise'])
                if row.get('hypothesis'):
                    texts.append(row['hypothesis'])
        text = '\n'.join(texts)
        print(f"    → {len(texts):,}개 문장, {len(text.encode('utf-8'))/1024/1024:.1f}MB")
        return text
    except Exception as e:
        print(f"    → 실패: {e}")
        return ""


def main():
    print()
    print("  한국어 코퍼스 수집")
    print("  ━━━━━━━━━━━━━━━━━━")
    print()

    all_text = ""

    # 소스별 다운로드
    all_text += download_nsmc() + "\n\n"
    all_text += download_kowiki() + "\n\n"
    all_text += download_kornli() + "\n\n"

    # 전처리: 한글만 남기기
    print("\n  전처리: 한글 + 공백만 남기기...")
    cleaned = clean_text(all_text)

    # 저장
    with open(OUT_FILE, 'w', encoding='utf-8') as f:
        f.write(cleaned)

    size_mb = os.path.getsize(OUT_FILE) / 1024 / 1024
    hangul_count = sum(1 for c in cleaned if '\uAC00' <= c <= '\uD7A3')

    print(f"\n  저장 완료: {OUT_FILE}")
    print(f"  파일 크기: {size_mb:.1f}MB")
    print(f"  한글 음절 수: {hangul_count:,}개")
    print()


if __name__ == '__main__':
    main()
