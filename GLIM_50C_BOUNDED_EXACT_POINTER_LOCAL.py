#!/usr/bin/env python3
"""GLIM50 본체 확률로 고르는 유한 정확 이름 포인터 로컬 시험."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import GLIM_50_COLAB as glim50
from GLIM_50_GENERATE_LOCAL import (
    load_checkpoint,
    model_step,
    verify_full_step,
)


EXPERIMENT_NAME = "GLIM50C_BOUNDED_EXACT_POINTER"
NAME_PAIRS = (
    ("라비엔", "라세온"),
    ("세노아", "세루아"),
    ("하모린", "하제온"),
    ("루카센", "루미엘"),
    ("나비온", "나루젠"),
)
EVENTS = (
    (
        "자료를 건넸다",
        "자료를 먼저 내민 사람은 ",
        "자료를 받아 든 사람은 ",
    ),
    (
        "비밀을 말했다",
        "비밀을 입 밖에 낸 사람은 ",
        "비밀을 전해 들은 사람은 ",
    ),
    (
        "계획을 설명했다",
        "계획을 말로 풀어낸 사람은 ",
        "계획 설명을 들은 사람은 ",
    ),
    (
        "열쇠를 전달했다",
        "열쇠를 내어 준 사람은 ",
        "열쇠를 받아 든 사람은 ",
    ),
)


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def build_examples() -> list[dict]:
    examples = []
    for name_pair_index, pair in enumerate(NAME_PAIRS):
        if len(pair[0]) != len(pair[1]) or pair[0][0] != pair[1][0]:
            raise AssertionError("matched names must share length and first character")
        for event_index, (predicate, subject_query, object_query) in enumerate(EVENTS):
            for role, query in ((1, subject_query), (0, object_query)):
                for swap, (subject, object_) in enumerate((pair, pair[::-1])):
                    subject_particle = "이" if has_jongseong(subject) else "가"
                    source = (
                        f"{subject}{subject_particle} {object_}에게 {predicate}. "
                        "잠시 뒤 두 사람은 다른 방으로 이동했다."
                    )
                    target = subject if role == 1 else object_
                    prompt = source + " " + query + target[0]
                    examples.append(
                        {
                            "group_id": (
                                f"N{name_pair_index}:E{event_index}:R{role}"
                            ),
                            "name_pair_index": name_pair_index,
                            "event_index": event_index,
                            "role": role,
                            "swap": swap,
                            "source": source,
                            "query": query,
                            "prompt": prompt,
                            "subject": subject,
                            "object": object_,
                            "candidates": [subject, object_],
                            "target": target,
                            "prefix": target[0],
                        }
                    )
    return examples


def encode_ledger(words: list[str]) -> bytes:
    if len(words) > 8:
        raise AssertionError("ledger entry cap exceeded")
    payload = bytearray([len(words)])
    for word in words:
        encoded = word.encode("utf-8")
        if len(encoded) > 0xFFFF:
            raise AssertionError("word payload too large")
        payload.extend(len(encoded).to_bytes(2, "little"))
        payload.extend(encoded)
    return bytes(payload)


def decode_ledger(payload: bytes) -> list[str]:
    if not payload:
        raise AssertionError("empty pointer payload")
    count = payload[0]
    offset = 1
    words = []
    for _ in range(count):
        if offset + 2 > len(payload):
            raise AssertionError("truncated pointer length")
        size = int.from_bytes(payload[offset : offset + 2], "little")
        offset += 2
        end = offset + size
        if end > len(payload):
            raise AssertionError("truncated pointer word")
        words.append(payload[offset:end].decode("utf-8"))
        offset = end
    if offset != len(payload):
        raise AssertionError("pointer payload has trailing bytes")
    return words


def model_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def prefill(model, prompt: str, char_to_id: dict[str, int], device: torch.device):
    states = None
    logits = None
    with torch.autocast(device_type="cuda", dtype=torch.float16) if device.type == "cuda" else torch.no_grad():
        for character in prompt:
            token = torch.tensor(
                [[char_to_id.get(character, 0)]],
                dtype=torch.long,
                device=device,
            )
            logits, states = model_step(model, token, states)
    return logits, states


@torch.inference_mode()
def continuation_score(
    model,
    logits: torch.Tensor,
    states,
    continuation: str,
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[float, int]:
    score = 0.0
    unknown = 0
    local_logits = logits
    local_states = states
    for character in continuation:
        token_id = char_to_id.get(character, 0)
        unknown += int(token_id == 0)
        score += float(
            torch.log_softmax(local_logits[0].float(), dim=-1)[token_id].cpu()
        )
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                local_logits, local_states = model_step(
                    model, token, local_states
                )
        else:
            local_logits, local_states = model_step(
                model, token, local_states
            )
    return score, unknown


@torch.inference_mode()
def greedy_completion(
    model,
    logits: torch.Tensor,
    states,
    length: int,
    id_to_char: dict[int, str],
    device: torch.device,
) -> str:
    output = []
    local_logits = logits
    local_states = states
    for _ in range(length):
        selected = int(torch.argmax(local_logits[0]).item())
        output.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], dtype=torch.long, device=device)
        if device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                local_logits, local_states = model_step(
                    model, token, local_states
                )
        else:
            local_logits, local_states = model_step(
                model, token, local_states
            )
    return "".join(output)


def accuracy(outputs: list[str], examples: list[dict]) -> float:
    return float(
        np.mean(
            [output == example["target"] for output, example in zip(outputs, examples)]
        )
    )


def role_accuracy(
    outputs: list[str], examples: list[dict], role: int
) -> float:
    mask = [index for index, row in enumerate(examples) if row["role"] == role]
    return float(
        np.mean([outputs[index] == examples[index]["target"] for index in mask])
    )


def pair_flip_accuracy(outputs: list[str], examples: list[dict]) -> float:
    groups: dict[str, list[int]] = {}
    for index, row in enumerate(examples):
        groups.setdefault(row["group_id"], []).append(index)
    correct = []
    for indices in groups.values():
        correct.append(
            int(
                len(indices) == 2
                and all(
                    outputs[index] == examples[index]["target"]
                    for index in indices
                )
                and outputs[indices[0]] != outputs[indices[1]]
            )
        )
    return float(np.mean(correct))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_50c_bounded_exact_pointer_results.json"
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(id_to_char), device)
    model.eval()
    digest_before = model_digest(model)
    examples = build_examples()

    aligned_outputs = []
    deranged_outputs = []
    baseline_outputs = []
    first_outputs = []
    second_outputs = []
    rows = []
    unknown_count = 0
    roundtrip_all = True
    write_exact = 0
    erase_exact = 0
    maximum_reads = 0
    for index, example in enumerate(examples, start=1):
        candidates = list(example["candidates"])
        payload = encode_ledger(candidates)
        ledger = decode_ledger(payload)
        roundtrip_all &= ledger == candidates
        write_exact += int(
            all(candidate in example["source"] for candidate in ledger)
        )
        logits, states = prefill(
            model, example["prompt"], char_to_id, device
        )
        scores = []
        for candidate in ledger:
            remainder = candidate[len(example["prefix"]) :]
            value, unknown = continuation_score(
                model,
                logits,
                states,
                remainder,
                char_to_id,
                device,
            )
            scores.append(value)
            unknown_count += unknown
        maximum_reads = max(
            maximum_reads,
            sum(len(candidate) - len(example["prefix"]) for candidate in ledger),
        )
        selected = int(np.argmax(np.asarray(scores)))
        aligned = ledger[selected]
        deranged = ledger[1 - selected]
        baseline = (
            example["prefix"]
            + greedy_completion(
                model,
                logits,
                states,
                len(example["target"]) - len(example["prefix"]),
                id_to_char,
                device,
            )
        )
        aligned_outputs.append(aligned)
        deranged_outputs.append(deranged)
        baseline_outputs.append(baseline)
        first_outputs.append(ledger[0])
        second_outputs.append(ledger[1])
        target_index = ledger.index(example["target"])
        rows.append(
            {
                "index": index - 1,
                **example,
                "scores": scores,
                "target_index": target_index,
                "selected_index": selected,
                "target_margin": float(
                    scores[target_index] - scores[1 - target_index]
                ),
                "aligned_output": aligned,
                "deranged_output": deranged,
                "baseline_output": baseline,
                "pointer_payload_bytes": len(payload),
            }
        )
        ledger.clear()
        erase_exact += int(not ledger)
        if index % 20 == 0:
            print(f"[PROGRESS] {index}/{len(examples)}", flush=True)

    aligned_accuracy = accuracy(aligned_outputs, examples)
    baseline_accuracy = accuracy(baseline_outputs, examples)
    deranged_accuracy = accuracy(deranged_outputs, examples)
    forced_first_accuracy = accuracy(first_outputs, examples)
    forced_second_accuracy = accuracy(second_outputs, examples)
    strongest_control = max(
        deranged_accuracy, forced_first_accuracy, forced_second_accuracy
    )
    aligned_subject = role_accuracy(aligned_outputs, examples, 1)
    aligned_object = role_accuracy(aligned_outputs, examples, 0)
    pair_flip = pair_flip_accuracy(aligned_outputs, examples)
    digest_after = model_digest(model)
    ordinary_identity = glim50.ordinary_forward_repeat_max_abs(
        model, len(id_to_char), device
    )
    mean_target_margin = float(
        np.mean([row["target_margin"] for row in rows])
    )
    gates = {
        "unknown_characters_zero": unknown_count == 0,
        "ledger_write_exact": write_exact == len(examples),
        "pointer_roundtrip_exact": roundtrip_all,
        "aligned_accuracy_ge_070": aligned_accuracy >= 0.70,
        "subject_accuracy_ge_065": aligned_subject >= 0.65,
        "object_accuracy_ge_065": aligned_object >= 0.65,
        "pair_flip_ge_070": pair_flip >= 0.70,
        "aligned_minus_strongest_control_ge_020": (
            aligned_accuracy - strongest_control >= 0.20
        ),
        "aligned_minus_baseline_ge_015": (
            aligned_accuracy - baseline_accuracy >= 0.15
        ),
        "erase_exact": erase_exact == len(examples),
        "bounded_two_candidate_read": maximum_reads <= 6,
        "ordinary_logits_bit_exact": ordinary_identity == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "GLIM50 본체 확률이 두 개의 동일길이·동일첫음절 참여자 주소 중 "
            "올바른 것을 골라 원문 이름을 유한 정확 재생할 수 있는가"
        ),
        "claim_boundary": (
            "참여자 두 명과 사건 경계를 사람이 제공한 명시적 질의판이다. "
            "자연 사건 훑기, 무제약 장편 결속, BPC 개선은 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "examples": len(examples),
        "name_pairs": len(NAME_PAIRS),
        "event_families": len(EVENTS),
        "candidate_budget": 2,
        "maximum_candidate_character_reads": maximum_reads,
        "aligned_accuracy": aligned_accuracy,
        "aligned_subject_accuracy": aligned_subject,
        "aligned_object_accuracy": aligned_object,
        "pair_flip_accuracy": pair_flip,
        "baseline_greedy_accuracy": baseline_accuracy,
        "deranged_address_accuracy": deranged_accuracy,
        "forced_first_accuracy": forced_first_accuracy,
        "forced_second_accuracy": forced_second_accuracy,
        "strongest_control_accuracy": strongest_control,
        "aligned_minus_strongest_control": (
            aligned_accuracy - strongest_control
        ),
        "aligned_minus_baseline": aligned_accuracy - baseline_accuracy,
        "mean_target_margin": mean_target_margin,
        "ledger_write_exact_rate": write_exact / len(examples),
        "pointer_roundtrip_exact": roundtrip_all,
        "erase_success_rate": erase_exact / len(examples),
        "unknown_character_count": unknown_count,
        "ordinary_forward_max_abs_difference": ordinary_identity,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "verification": verification,
        "gates": gates,
        "verdict": "GLIM50C_PASS" if passed else "GLIM50C_FAIL",
        "rows": rows,
    }
    output = Path(args.output).resolve()
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[ALIGNED] all={aligned_accuracy:.4f} "
        f"subject={aligned_subject:.4f} object={aligned_object:.4f} "
        f"pair_flip={pair_flip:.4f} margin={mean_target_margin:+.4f}"
    )
    print(
        f"[CONTROLS] baseline={baseline_accuracy:.4f} "
        f"deranged={deranged_accuracy:.4f} "
        f"first={forced_first_accuracy:.4f} "
        f"second={forced_second_accuracy:.4f} "
        f"strongest={strongest_control:.4f}"
    )
    print(
        f"[GAPS] control={aligned_accuracy - strongest_control:+.4f} "
        f"baseline={aligned_accuracy - baseline_accuracy:+.4f}"
    )
    print(
        f"[INVARIANTS] write={write_exact / len(examples):.4f} "
        f"roundtrip={roundtrip_all} erase={erase_exact / len(examples):.4f} "
        f"ordinary_max_abs={ordinary_identity:.8f} "
        f"digest={digest_before == digest_after}"
    )
    print(
        f"[VERDICT] {report['verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")


if __name__ == "__main__":
    main()
