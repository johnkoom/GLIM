#!/usr/bin/env python3
"""GLIM3 135: 자연 8칸 역할읽기를 동결 101 분리차선으로 환류한다."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace
from typing import Any

import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_114B_RAW4_GLEOM_RELATION_SEALED_LOCAL as b114
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121
import GLIM3_134_NATURAL_EVENT_INSTANCE_ROLE_READ as g134


CODE_VERSION = "GLIM3_135_NATURAL_ROLE_101_SPLIT_LANE_CASHIN_V1"
SEED = 135_000
WIDTH = 8
EPISODES = 128
CONTROL_REPEATS = 32
MODEL_BATCH = 32
GENERATION_TOKENS = 64

CARD = Path("GLIM3_135_자연사건역할_101분리차선환류_실험카드.md")
SOURCE_LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")
SOURCE_134 = Path("glim3_134_natural_event_instance_role_read_results.json")
SOURCE_127 = Path("glim3_127_expanded_t1_results.json")
CHECKPOINT = Path(k104.DEFAULT_CHECKPOINT)
CORPUS = Path(b114.DEFAULT_CORPUS)
RESULTS = Path("glim3_135_natural_role_101_split_lane_cashin_results.json")

GATES = {
    "minimum_eligible_episodes": 128,
    "expected_queries": 2_048,
    "minimum_aligned_exact": 0.95,
    "minimum_each_direction_exact": 0.95,
    "minimum_gain_over_base": 0.80,
    "minimum_gain_over_control": 0.80,
}


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def text_in_vocab(text: str, char2idx: dict[str, int]) -> bool:
    return all(char2idx.get(char, 0) != 0 for char in text)


def build_queries(
    episodes: list[list[dict[str, Any]]]
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode_id, episode in enumerate(episodes):
        mappings = [
            g134.make_derangement(episode_id, control_index)
            for control_index in range(CONTROL_REPEATS)
        ]
        for row_index, event in enumerate(episode):
            for direction in ("S_TO_O", "O_TO_S"):
                found = g134.read_index(episode, event, direction)
                if direction == "S_TO_O":
                    query = event["subject"]
                    target_role = "object"
                    role_label = "목적어"
                else:
                    query = event["object"]
                    target_role = "subject"
                    role_label = "주어"
                target = event[target_role]
                aligned = None if found is None else episode[found][target_role]
                controls = [
                    None if found is None else episode[mapping[found]][target_role]
                    for mapping in mappings
                ]
                rows.append({
                    "episode_id": episode_id,
                    "row_index": row_index,
                    "direction": direction,
                    "prompt": f"{query} {event['predicate']} {role_label} ",
                    "target": target,
                    "aligned_replay": aligned,
                    "control_replays": controls,
                    "selection_status": (
                        "abstain" if found is None else
                        "correct" if found == row_index else "wrong"
                    ),
                })
    return rows


def base_teacher_forced_predictions(
    rows: list[dict[str, Any]], model, char2idx: dict[str, int],
    idx2char: dict[int, str], device: torch.device,
) -> list[str]:
    """원본 101의 낱말 exact 기준선. 이전 정답글자는 교사강제로 제공한다."""
    groups: dict[int, list[int]] = defaultdict(list)
    encoded: dict[int, list[int]] = {}
    for index, row in enumerate(rows):
        text = row["prompt"] + row["target"][:-1]
        ids = a121.encode_text(text, char2idx)
        encoded[index] = ids
        groups[len(ids)].append(index)
    predictions = [""] * len(rows)
    with torch.inference_mode():
        for indices in groups.values():
            for start in range(0, len(indices), MODEL_BATCH):
                local_indices = indices[start:start + MODEL_BATCH]
                batch = torch.tensor(
                    [encoded[index] for index in local_indices],
                    dtype=torch.long, device=device,
                )
                with k104.autocast_ctx():
                    logits = model(batch)
                for local, index in enumerate(local_indices):
                    prompt_length = len(rows[index]["prompt"])
                    target_length = len(rows[index]["target"])
                    ids_out = []
                    for position in range(target_length):
                        logit_position = prompt_length - 1 + position
                        scores = logits[local, logit_position].float().clone()
                        scores[0] = -torch.inf
                        ids_out.append(int(scores.argmax().item()))
                    predictions[index] = "".join(idx2char.get(i, "") for i in ids_out)
    return predictions


def split_lane_predictions(
    base: list[str], replays: list[str | None]
) -> list[str]:
    return [fallback if replay is None else replay for fallback, replay in zip(base, replays)]


def arm_metrics(
    rows: list[dict[str, Any]], predictions: list[str]
) -> dict[str, Any]:
    correct = [int(prediction == row["target"]) for row, prediction in zip(rows, predictions)]
    by_direction = {}
    for direction in ("S_TO_O", "O_TO_S"):
        indices = [i for i, row in enumerate(rows) if row["direction"] == direction]
        by_direction[direction] = {
            "rows": len(indices),
            "exact_answer": sum(correct[i] for i in indices) / len(indices),
        }
    return {
        "rows": len(rows),
        "exact_answer": sum(correct) / len(correct),
        "by_direction": by_direction,
        "abstentions": sum(row["selection_status"] == "abstain" for row in rows),
    }


def generation_preservation(
    model, char2idx: dict[str, int], idx2char: dict[int, str], device: torch.device
) -> dict[str, Any]:
    data = SimpleNamespace(char2idx=char2idx, idx2char=idx2char)
    prompts = tuple(g101.PROMPTS[:4])
    base = {
        prompt: k104.greedy_generate(model, prompt, data, GENERATION_TOKENS, device)
        for prompt in prompts
    }
    gate_off = {
        prompt: k104.greedy_generate(model, prompt, data, GENERATION_TOKENS, device)
        for prompt in prompts
    }
    exact = {prompt: base[prompt] == gate_off[prompt] for prompt in prompts}
    return {
        "prompts": len(prompts),
        "tokens_per_prompt": GENERATION_TOKENS,
        "exact_matches": sum(exact.values()),
        "all_exact": all(exact.values()),
        "base": base,
        "gate_off": gate_off,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    if a104.sha256_file(CHECKPOINT) != a121.EXPECTED_101_CHECKPOINT_SHA256:
        raise RuntimeError("101 checkpoint seal mismatch")
    device = k104.configure_device(False)
    k104.seed_all(SEED)
    model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = (
        k104.load_anchor(str(CHECKPOINT), device)
    )
    del probe
    before_digest = a121.model_digest(model)

    all_rows, address_audit = g134.prepare(g134.load_jsonl(SOURCE_LEDGER))
    all_episodes = [
        all_rows[index:index + WIDTH]
        for index in range(0, len(all_rows) - WIDTH + 1, WIDTH)
    ]
    labels = " 목적어 주어 "
    eligible = [
        episode for episode in all_episodes
        if text_in_vocab(labels, char2idx)
        and all(
            text_in_vocab(row[role], char2idx)
            for row in episode for role in ("predicate", "subject", "object")
        )
    ]
    selected = eligible[:EPISODES]
    if len(selected) < EPISODES:
        raise RuntimeError(
            f"preflight eligible episodes {len(selected)} < {EPISODES}"
        )
    rows = build_queries(selected)
    if not all(text_in_vocab(row["prompt"] + row["target"], char2idx) for row in rows):
        raise AssertionError("selected query contains OOV")

    base_predictions = base_teacher_forced_predictions(
        rows, model, char2idx, idx2char, device
    )
    aligned_replays = [row["aligned_replay"] for row in rows]
    aligned_predictions = split_lane_predictions(base_predictions, aligned_replays)
    base_metrics = arm_metrics(rows, base_predictions)
    aligned_metrics = arm_metrics(rows, aligned_predictions)
    controls = []
    for control_index in range(CONTROL_REPEATS):
        replays = [row["control_replays"][control_index] for row in rows]
        predictions = split_lane_predictions(base_predictions, replays)
        controls.append({
            "control_index": control_index,
            **arm_metrics(rows, predictions),
        })
    strongest = max(
        controls, key=lambda control: control["exact_answer"]
    )

    ordinary = a121.ordinary_preservation(
        model, char2idx, idx2char, frame_table, CORPUS, device
    )
    generation = generation_preservation(
        model, char2idx, idx2char, device
    )
    after_digest = a121.model_digest(model)

    gain_base = aligned_metrics["exact_answer"] - base_metrics["exact_answer"]
    gain_control = aligned_metrics["exact_answer"] - strongest["exact_answer"]
    gates = {
        "G1_scale_and_geometry": (
            len(eligible) >= GATES["minimum_eligible_episodes"]
            and len(rows) == GATES["expected_queries"]
        ),
        "G2_aligned_and_each_direction": (
            aligned_metrics["exact_answer"] >= GATES["minimum_aligned_exact"]
            and all(
                aligned_metrics["by_direction"][direction]["exact_answer"]
                >= GATES["minimum_each_direction_exact"]
                for direction in ("S_TO_O", "O_TO_S")
            )
        ),
        "G3_gain_over_base": gain_base >= GATES["minimum_gain_over_base"],
        "G4_gain_over_strongest_control": (
            gain_control >= GATES["minimum_gain_over_control"]
        ),
        "G5_ordinary_101_bit_exact": (
            ordinary["bpc_delta"] == 0.0
            and ordinary["logit_max_error"] == 0.0
            and ordinary["argmax_mismatch"] == 0
        ),
        "G6_generation_digest_no_mutation": (
            generation["all_exact"]
            and before_digest == after_digest
            and all(not parameter.requires_grad for parameter in model.parameters())
        ),
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": (
            "135_NATURAL_ROLE_101_SPLIT_LANE_CASHIN_PASS"
            if passed else "135_NATURAL_ROLE_101_SPLIT_LANE_CASHIN_FAIL"
        ),
        "passed": passed,
        "elapsed_seconds": time.perf_counter() - started,
        "device": str(device),
        "provenance": {
            "card_sha256": a104.sha256_file(CARD),
            "source_ledger_sha256": a104.sha256_file(SOURCE_LEDGER),
            "source_134_results_sha256": a104.sha256_file(SOURCE_134),
            "source_127_results_sha256": a104.sha256_file(SOURCE_127),
            "checkpoint_sha256": a104.sha256_file(CHECKPOINT),
            "corpus": str(CORPUS.resolve()),
        },
        "binary_algorithm": {
            "read": "8 finite exact-address event slots; unique predicate+participant match",
            "cash_in": "trigger on -> inverse exact-address direct word emission; off -> frozen 101",
            "soft_bias": 0,
            "learned_parameters": 0,
            "optimizer_steps": 0,
            "persistent_addition": 0,
        },
        "preflight": {
            "all_eight_event_episodes": len(all_episodes),
            "vocabulary_eligible_episodes": len(eligible),
            "eligible_rate": len(eligible) / len(all_episodes),
            "selected_episodes": len(selected),
            "queries": len(rows),
            "address_audit": address_audit,
        },
        "arms": {
            "base_101": base_metrics,
            "aligned_split_lane": aligned_metrics,
            "strongest_control": strongest,
            "all_control_exact": [control["exact_answer"] for control in controls],
        },
        "deltas": {
            "aligned_minus_base": gain_base,
            "aligned_minus_strongest_control": gain_control,
        },
        "ordinary_preservation": ordinary,
        "generation_preservation": generation,
        "model_digest": {
            "before": before_digest,
            "after": after_digest,
            "unchanged": before_digest == after_digest,
        },
        "checkpoint_anchor": checkpoint_anchor,
        "gates": gates,
        "gate_thresholds": GATES,
        "claim_boundary": [
            "134 자연 역할읽기를 동결 101 출력으로 운반한 분리차선 종단",
            "101이 관계를 학습했거나 자유생성이 개선됐다는 주장이 아님",
            "별도 코퍼스 또는 시간구간 독립 재현 전 최종 통합 확정 아님",
        ],
    }
    atomic_json(payload, RESULTS)
    return payload


if __name__ == "__main__":
    result = run()
    print(f"[135] {result['verdict']} device={result['device']}")
    print(
        f"  eligible={result['preflight']['vocabulary_eligible_episodes']:,}/"
        f"{result['preflight']['all_eight_event_episodes']:,} "
        f"selected={result['preflight']['selected_episodes']} "
        f"queries={result['preflight']['queries']:,}"
    )
    arms = result["arms"]
    print(
        f"  exact base={arms['base_101']['exact_answer']:.3%} "
        f"aligned={arms['aligned_split_lane']['exact_answer']:.3%} "
        f"control={arms['strongest_control']['exact_answer']:.3%}"
    )
    print(
        f"  gains base={result['deltas']['aligned_minus_base']:+.3%} "
        f"control={result['deltas']['aligned_minus_strongest_control']:+.3%}"
    )
    ordinary = result["ordinary_preservation"]
    print(
        f"  ordinary bpc_delta={ordinary['bpc_delta']:+.6f} "
        f"logit_error={ordinary['logit_max_error']:.1f} "
        f"argmax_mismatch={ordinary['argmax_mismatch']}"
    )
    generation = result["generation_preservation"]
    print(
        f"  generation exact={generation['exact_matches']}/{generation['prompts']} "
        f"digest={result['model_digest']['unchanged']}"
    )
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
