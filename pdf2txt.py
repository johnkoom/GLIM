#!/usr/bin/env python3
"""PDF -> UTF-8 텍스트 추출 (한글 PDF용).

콘솔(CP949)로 출력하면 깨지므로 항상 UTF-8 파일로 저장한다.
루미는 저장된 .txt를 Read 툴로 읽으면 한글이 정상으로 보인다.

사용:
    python pdf2txt.py "문서.pdf"                # 같은 이름 .txt 생성
    python pdf2txt.py "문서.pdf" -o out.txt     # 출력 경로 지정
    python pdf2txt.py "문서.pdf" -p 1-5         # 페이지 범위
    python pdf2txt.py "문서.pdf" --layout       # pdfplumber(표 보존형)
"""

import argparse
import os
import re
import sys


def parse_pages(spec, total):
    if not spec:
        return range(total)
    out = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if "-" in chunk:
            a, b = chunk.split("-", 1)
            out.extend(range(int(a) - 1, min(int(b), total)))
        else:
            out.append(int(chunk) - 1)
    return [i for i in out if 0 <= i < total]


def extract_fitz(path, pages_spec):
    import fitz

    doc = fitz.open(path)
    pages = parse_pages(pages_spec, doc.page_count)
    parts = []
    for i in pages:
        parts.append(f"\n===== [p.{i + 1}] =====\n")
        parts.append(doc[i].get_text("text"))
    doc.close()
    return "".join(parts)


def extract_plumber(path, pages_spec):
    import pdfplumber

    parts = []
    with pdfplumber.open(path) as pdf:
        pages = parse_pages(pages_spec, len(pdf.pages))
        for i in pages:
            page = pdf.pages[i]
            parts.append(f"\n===== [p.{i + 1}] =====\n")
            parts.append(page.extract_text(layout=True) or "")
            for table in page.extract_tables() or []:
                parts.append("\n--- table ---\n")
                for row in table:
                    cells = ["" if c is None else str(c).replace("\n", " ") for c in row]
                    parts.append(" | ".join(cells) + "\n")
    return "".join(parts)


def compact(text, indent_cap=4):
    """레이아웃 어순은 유지하되 과도한 공백을 줄여 토큰을 아낀다."""
    lines = []
    blank = 0
    for raw in text.split("\n"):
        line = raw.rstrip()
        if not line.strip():
            blank += 1
            if blank <= 1:
                lines.append("")
            continue
        blank = 0
        stripped = line.lstrip()
        indent = min(len(line) - len(stripped), indent_cap)
        # 줄 안의 긴 공백(열 구분)은 흔적만 남긴다
        body = re.sub(r" {3,}", "   ", stripped)
        lines.append(" " * indent + body)
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pdf")
    ap.add_argument("-o", "--out")
    ap.add_argument("-p", "--pages", help="예: 1-5 또는 2,4,7")
    ap.add_argument(
        "--raw",
        action="store_true",
        help="fitz 원본 추출(빠르지만 한글 문장부호 어순이 꼬일 수 있음)",
    )
    ap.add_argument("--no-compact", action="store_true", help="공백 압축 끄기")
    args = ap.parse_args()

    if not os.path.isfile(args.pdf):
        sys.exit(f"not found: {args.pdf}")

    # 기본은 pdfplumber layout: 한글 문장부호 어순이 정확하다.
    text = (
        extract_fitz(args.pdf, args.pages)
        if args.raw
        else extract_plumber(args.pdf, args.pages)
    )
    if not args.no_compact:
        text = compact(text)

    out = args.out or os.path.splitext(args.pdf)[0] + ".txt"
    with open(out, "w", encoding="utf-8") as f:
        f.write(text)
    print(f"[OK] {len(text)} chars -> {out}")


if __name__ == "__main__":
    main()
