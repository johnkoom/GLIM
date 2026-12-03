#!/usr/bin/env python3
"""추가 한국어 데이터 확보"""
import os
import re

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_FILE = os.path.join(OUT_DIR, "korean_corpus.txt")


def clean_text(text):
    text = re.sub(r'[^\uAC00-\uD7A3\s]', '', text)
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


def try_dataset(name, config=None, split="train", text_field="text", limit_mb=40):
    """범용 데이터셋 로더"""
    from datasets import load_dataset
    print(f"  시도: {name} (config={config})...", end=" ", flush=True)
    try:
        if config:
            ds = load_dataset(name, config, split=split)
        else:
            ds = load_dataset(name, split=split)

        texts = []
        size = 0
        target = limit_mb * 1024 * 1024
        for row in ds:
            t = row.get(text_field, '')
            if t and len(t) > 10:
                texts.append(t)
                size += len(t.encode('utf-8'))
                if size >= target:
                    break

        text = '\n'.join(texts)
        mb = len(text.encode('utf-8')) / 1024 / 1024
        print(f"성공! {len(texts):,}개, {mb:.1f}MB")
        return text
    except Exception as e:
        print(f"실패 ({e})")
        return ""


def main():
    print()
    print("  추가 한국어 데이터 수집")
    print("  ━━━━━━━━━━━━━━━━━━━━━━━")
    print()

    extra = ""

    # 여러 데이터셋 시도
    datasets_to_try = [
        ("skt/ko-wiki-v1-processed", None, "train", "text", 40),
        ("klue/klue", "nli", "train", "premise", 10),
        ("klue/klue", "sts", "train", "sentence1", 10),
        ("kor_nli", "snli", "train", "premise", 10),
        ("ko_wiki_v1_processed", None, "train", "text", 40),
        ("heegyu/namuwiki", None, "train", "text", 40),
        ("beomi/kowikitext", None, "train", "text", 40),
        ("psyche/kowiki", None, "train", "text", 40),
    ]

    for name, config, split, field, limit in datasets_to_try:
        result = try_dataset(name, config, split, field, limit)
        if result:
            extra += result + "\n\n"
        # 50MB 이상 모이면 충분
        if len(extra.encode('utf-8')) > 50 * 1024 * 1024:
            break

    if not extra:
        print("\n  추가 데이터 없음. 기존 74MB로 진행.")
        return

    # 기존 파일에 추가
    print("\n  전처리 + 기존 파일에 추가...")
    cleaned = clean_text(extra)

    with open(OUT_FILE, 'a', encoding='utf-8') as f:
        f.write('\n\n' + cleaned)

    size_mb = os.path.getsize(OUT_FILE) / 1024 / 1024
    print(f"  최종 파일: {size_mb:.1f}MB")
    print()


if __name__ == '__main__':
    main()
