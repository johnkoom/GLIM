#!/usr/bin/env python3
"""GLIM50 온도/후보 수의 봉인된 로컬 추출 지도 실험."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from GLIM_50_GENERATE_LOCAL import (
    autocast_context,
    choose_token,
    load_checkpoint,
    model_step,
    seed_everything,
    verify_full_step,
)


EXPERIMENT_NAME = "GLIM50A_DECODE_MAP"
BASELINE = (0.80, 40)
CONFIGS = (
    (0.60, 20),
    (0.60, 40),
    (0.60, 80),
    (0.70, 40),
    BASELINE,
    (0.80, 20),
    (0.80, 80),
    (0.90, 40),
    (1.00, 20),
    (1.00, 40),
    (1.00, 80),
)
PROMPTS = (
    "회의가 끝난 뒤 민수는 보고서를 지연에게 건네며",
    "낡은 우주선이 목성의 그림자에 들어서자",
    "강아지가 문 앞에서 계속 짖은 이유는",
    "도서관에서 발견한 오래된 편지에는",
)
SEEDS = (50101, 50201)
MAX_NEW = 96


def text_metrics(text: str) -> dict[str, float]:
    trigrams = [
        text[index : index + 3] for index in range(max(0, len(text) - 2))
    ]
    repeat_rate = (
        0.0 if not trigrams else 1.0 - len(set(trigrams)) / len(trigrams)
    )
    return {
        "trigram_repeat_rate": float(repeat_rate),
        "unique_character_ratio": (
            float(len(set(text)) / len(text)) if text else 0.0
        ),
    }


@torch.inference_mode()
def generate_measured(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> dict:
    seed_everything(seed)
    states = None
    logits = None
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    with autocast_context(device):
        for token_id in prompt_ids:
            token = torch.tensor([[token_id]], device=device, dtype=torch.long)
            logits, states = model_step(model, token, states)

    generated: list[str] = []
    raw_nll: list[float] = []
    unknown_count = 0
    for _ in range(max_new):
        raw_log_probabilities = torch.log_softmax(logits[0].float(), dim=-1)
        selected = choose_token(logits[0], temperature, top_k)
        raw_nll.append(float(-raw_log_probabilities[selected].cpu()))
        unknown_count += int(selected == 0)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, states = model_step(model, token, states)

    text = "".join(generated)
    return {
        "text": text,
        **text_metrics(text),
        "mean_raw_nll": float(statistics.fmean(raw_nll)),
        "unknown_count": int(unknown_count),
    }


def config_name(temperature: float, top_k: int) -> str:
    return f"T{temperature:.2f}_K{top_k}"


def aggregate(records: list[dict]) -> dict:
    return {
        "mean_trigram_repeat_rate": float(
            statistics.fmean(r["trigram_repeat_rate"] for r in records)
        ),
        "max_trigram_repeat_rate": float(
            max(r["trigram_repeat_rate"] for r in records)
        ),
        "mean_unique_character_ratio": float(
            statistics.fmean(r["unique_character_ratio"] for r in records)
        ),
        "mean_raw_nll": float(statistics.fmean(r["mean_raw_nll"] for r in records)),
        "unknown_count": int(sum(r["unknown_count"] for r in records)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_50a_decode_map_results.json"
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(id_to_char), device)
    model.eval()

    print(
        f"[{EXPERIMENT_NAME}] device={device} checkpoint={checkpoint.name} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    print(
        f"[VERIFY] rel={verification['relative_error']:.3e} "
        f"argmax_mismatch={verification['argmax_mismatch']:.3e}"
    )
    started = time.perf_counter()
    results: dict[str, dict] = {}
    for config_index, (temperature, top_k) in enumerate(CONFIGS, start=1):
        name = config_name(temperature, top_k)
        records = []
        for seed_index, seed_base in enumerate(SEEDS):
            for prompt_index, prompt in enumerate(PROMPTS):
                paired_seed = seed_base + prompt_index
                measured = generate_measured(
                    model,
                    prompt,
                    char_to_id,
                    id_to_char,
                    device,
                    MAX_NEW,
                    temperature,
                    top_k,
                    paired_seed,
                )
                records.append(
                    {
                        "pair_id": f"S{seed_index}_P{prompt_index}",
                        "seed": paired_seed,
                        "prompt": prompt,
                        **measured,
                    }
                )
        summary = aggregate(records)
        results[name] = {
            "temperature": temperature,
            "top_k": top_k,
            "records": records,
            "aggregate": summary,
        }
        print(
            f"[MAP {config_index:02d}/{len(CONFIGS)}] {name} "
            f"repeat={summary['mean_trigram_repeat_rate']:.4f} "
            f"unique={summary['mean_unique_character_ratio']:.4f} "
            f"raw_nll={summary['mean_raw_nll']:.4f} "
            f"worst={summary['max_trigram_repeat_rate']:.4f}",
            flush=True,
        )

    baseline_name = config_name(*BASELINE)
    baseline = results[baseline_name]
    baseline_by_pair = {
        record["pair_id"]: record for record in baseline["records"]
    }
    baseline_aggregate = baseline["aggregate"]
    eligible: list[str] = []
    for name, result in results.items():
        candidate = result["aggregate"]
        paired_repeat_wins = sum(
            record["trigram_repeat_rate"]
            < baseline_by_pair[record["pair_id"]]["trigram_repeat_rate"]
            for record in result["records"]
        )
        deltas = {
            "mean_repeat": (
                candidate["mean_trigram_repeat_rate"]
                - baseline_aggregate["mean_trigram_repeat_rate"]
            ),
            "mean_unique": (
                candidate["mean_unique_character_ratio"]
                - baseline_aggregate["mean_unique_character_ratio"]
            ),
            "mean_raw_nll": (
                candidate["mean_raw_nll"] - baseline_aggregate["mean_raw_nll"]
            ),
            "max_repeat": (
                candidate["max_trigram_repeat_rate"]
                - baseline_aggregate["max_trigram_repeat_rate"]
            ),
        }
        gates = {
            "mean_repeat_improves_ge_002": deltas["mean_repeat"] <= -0.02,
            "unique_drop_le_002": deltas["mean_unique"] >= -0.02,
            "raw_nll_regression_le_015": deltas["mean_raw_nll"] <= 0.15,
            "worst_repeat_regression_le_005": deltas["max_repeat"] <= 0.05,
            "paired_repeat_wins_ge_5_of_8": paired_repeat_wins >= 5,
            "unknown_zero": candidate["unknown_count"] == 0,
        }
        result["vs_baseline"] = {
            "deltas": deltas,
            "paired_repeat_wins": int(paired_repeat_wins),
            "gates": gates,
            "passed": all(gates.values()),
        }
        if name != baseline_name and all(gates.values()):
            eligible.append(name)

    eligible.sort(
        key=lambda name: (
            results[name]["aggregate"]["mean_trigram_repeat_rate"],
            results[name]["aggregate"]["mean_raw_nll"],
        )
    )
    winner = eligible[0] if eligible else baseline_name
    verdict = "GLIM50A_PASS" if eligible else "GLIM50A_RETAIN_BASELINE"
    elapsed = time.perf_counter() - started
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": "온도와 후보 수만 바꿔 반복을 줄이되 확률 품질을 보존할 수 있는가",
        "claim_boundary": (
            "추출 설정 승리는 모형 학습, 의미 이해, 참여자 결속 향상을 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "prompts": list(PROMPTS),
        "seeds": list(SEEDS),
        "max_new": MAX_NEW,
        "baseline": baseline_name,
        "configs": results,
        "eligible": eligible,
        "winner": winner,
        "verdict": verdict,
        "elapsed_seconds": elapsed,
        "verification": verification,
    }
    output = Path(args.output).resolve()
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    winner_summary = results[winner]["aggregate"]
    print(
        f"[VERDICT] {verdict} winner={winner} eligible={eligible} "
        f"repeat={winner_summary['mean_trigram_repeat_rate']:.4f} "
        f"unique={winner_summary['mean_unique_character_ratio']:.4f} "
        f"raw_nll={winner_summary['mean_raw_nll']:.4f} "
        f"elapsed={elapsed:.1f}s"
    )
    print(f"[SAVE] {output}")


if __name__ == "__main__":
    main()
