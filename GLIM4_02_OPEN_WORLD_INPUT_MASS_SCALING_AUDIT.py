#!/usr/bin/env python3
"""Sealed census of naturally unseen Hangul input mass across corpus scales."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parent
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
CONTRACT = ROOT / "GLIM4_02_OPEN_WORLD_INPUT_MASS_SCALING_CONTRACT_2026-08-27.md"
OUTPUT = ROOT / "GLIM4_02_OPEN_WORLD_INPUT_MASS_SCALING_RESULT_2026-08-27.json"
TRAIN_SIZES = (1_000_000, 10_000_000, 40_000_000, 100_000_000)
EVAL_CHARS = 2_000_000
HANGUL_BEGIN = 0xAC00
HANGUL_END = 0xD7A3
HANGUL_COUNT = HANGUL_END - HANGUL_BEGIN + 1


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def is_hangul_syllable(ch: str) -> bool:
    return HANGUL_BEGIN <= ord(ch) <= HANGUL_END


def inspect_scale(train_chars: int) -> dict:
    with CORPUS.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        train = handle.read(train_chars)
        evaluation = handle.read(EVAL_CHARS)

    if len(train) != train_chars or len(evaluation) != EVAL_CHARS:
        raise RuntimeError(
            f"corpus too short: train={len(train)}/{train_chars}, "
            f"eval={len(evaluation)}/{EVAL_CHARS}"
        )

    seen = {ch for ch in train if is_hangul_syllable(ch)}
    eval_hangul = Counter(ch for ch in evaluation if is_hangul_syllable(ch))
    unseen = {ch: count for ch, count in eval_hangul.items() if ch not in seen}
    unseen_tokens = int(sum(unseen.values()))
    eval_hangul_tokens = int(sum(eval_hangul.values()))
    mass_all = unseen_tokens / len(evaluation)
    mass_hangul = unseen_tokens / eval_hangul_tokens if eval_hangul_tokens else 0.0
    proxy = mass_all * math.log2(HANGUL_COUNT)

    return {
        "train_characters": train_chars,
        "evaluation_characters": len(evaluation),
        "train_seen_hangul_types": len(seen),
        "evaluation_hangul_tokens": eval_hangul_tokens,
        "evaluation_hangul_types": len(eval_hangul),
        "unseen_hangul_tokens": unseen_tokens,
        "unseen_hangul_types": len(unseen),
        "unseen_mass_all_characters": mass_all,
        "unseen_mass_within_hangul": mass_hangul,
        "optimistic_uniform_proxy_bpc": proxy,
        "top_unseen": [
            {"character": ch, "count": count, "codepoint": f"U+{ord(ch):04X}"}
            for ch, count in sorted(unseen.items(), key=lambda item: (-item[1], ord(item[0])))[:32]
        ],
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUTPUT}")
    if not CORPUS.is_file() or not CONTRACT.is_file():
        raise FileNotFoundError("sealed corpus or contract missing")

    rows = [inspect_scale(size) for size in TRAIN_SIZES]
    by_size = {row["train_characters"]: row for row in rows}
    row_10m = by_size[10_000_000]
    row_100m = by_size[100_000_000]
    proxy_ratio = (
        row_100m["optimistic_uniform_proxy_bpc"]
        / row_10m["optimistic_uniform_proxy_bpc"]
        if row_10m["optimistic_uniform_proxy_bpc"] > 0
        else 0.0
    )
    gates = {
        "mass_100m_ge_0_00372": row_100m["unseen_mass_all_characters"] >= 0.00372,
        "types_100m_ge_32": row_100m["unseen_hangul_types"] >= 32,
        "proxy_100m_ge_0_05_bpc": row_100m["optimistic_uniform_proxy_bpc"] >= 0.05,
        "proxy_100m_over_10m_ge_0_50": proxy_ratio >= 0.50,
    }
    passed = all(gates.values())
    payload = {
        "schema": "GLIM4_02_OPEN_WORLD_INPUT_MASS_SCALING_V1",
        "verdict": (
            "OPEN_WORLD_INPUT_MASS_GATE_PASS__OWNERSHIP_AND_MODEL_UNPROVEN"
            if passed
            else "OPEN_WORLD_INPUT_MASS_GATE_FAIL__DO_NOT_USE_AS_PRIMARY_SCALING_ROUTE"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "configuration": {
            "corpus": str(CORPUS),
            "train_sizes": list(TRAIN_SIZES),
            "evaluation_characters_per_scale": EVAL_CHARS,
            "hangul_range": ["U+AC00", "U+D7A3"],
            "hangul_syllable_count": HANGUL_COUNT,
            "decode_errors": "ignore",
        },
        "scales": rows,
        "derived": {"proxy_100m_over_10m": proxy_ratio},
        "gates": gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "corpus_size_bytes": CORPUS.stat().st_size,
            "corpus_sha256_not_computed_due_to_1_17gb": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
