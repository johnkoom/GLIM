#!/usr/bin/env python3
"""Call the live GLIM55F web app under fixed paired generation settings."""

from __future__ import annotations

import argparse
import json
import urllib.request
from collections import Counter
from pathlib import Path

DEFAULT_URL = "http://127.0.0.1:8773/api/generate"
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


def text_metrics(text: str) -> dict[str, float]:
    trigrams = [text[index : index + 3] for index in range(len(text) - 2)]
    repeated = (
        sum(count - 1 for count in Counter(trigrams).values() if count > 1)
        / len(trigrams)
        if trigrams
        else 0.0
    )
    return {
        "trigram_repeat_rate": repeated,
        "unique_character_ratio": len(set(text)) / max(1, len(text)),
    }


def generate(payload: dict, url: str) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument(
        "--experiment",
        default="GLIM55F_EXACT_UNIQUE_ROLLING_LEDGER",
    )
    parser.add_argument(
        "--output", default="glim_55f_webapp_generation_audit.json"
    )
    args = parser.parse_args()
    rows = []
    for mode, temperature, top_k, seed_base in (
        ("greedy", 0.0, 0, 21000),
        ("sample", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(PROMPTS):
            for variant in ("baseline", "candidate"):
                payload = {
                    "prompt": prompt,
                    "variant": variant,
                    "mode": mode,
                    "max_new": 128,
                    "temperature": temperature,
                    "top_k": top_k,
                    "seed": seed_base + index,
                }
                result = generate(payload, args.url)
                continuation = result["continuation"]
                rows.append(
                    {
                        **payload,
                        "continuation": continuation,
                        **text_metrics(continuation),
                        "elapsed_seconds": result["elapsed_seconds"],
                    }
                )
                print(
                    f"[{mode}/{variant}] {prompt} -> "
                    f"{continuation[:54]!r}"
                )
    output = Path(args.output).resolve()
    output.write_text(
        json.dumps(
            {
                "experiment_name": args.experiment,
                "url": args.url,
                "records": rows,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[SAVE] {output}")


if __name__ == "__main__":
    main()
