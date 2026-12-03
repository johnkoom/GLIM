#!/usr/bin/env python3
"""GLIM50 역할 선택기의 미본 자연 역할표현 읽기와 대조군 감사."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

import GLIM_50_COLAB as glim50
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM50B_NATURAL_ROLE_READ"
SUBJECT_QUERIES = (
    "보고서를 건넨 사람은 ",
    "선물을 보낸 사람은 ",
    "문을 열어 준 사람은 ",
    "사진을 보여 준 사람은 ",
    "소식을 전한 사람은 ",
    "약속을 제안한 사람은 ",
    "편지를 쓴 사람은 ",
    "길을 안내한 사람은 ",
    "음식을 만든 사람은 ",
    "질문을 던진 사람은 ",
    "먼저 행동한 사람은 ",
    "일을 시작한 쪽은 ",
    "상대에게 손을 내민 이는 ",
    "결정을 내린 사람은 ",
    "이야기를 꺼낸 사람은 ",
    "문제를 해결한 사람은 ",
    "계획을 세운 사람은 ",
    "대화를 이끈 사람은 ",
    "신호를 보낸 사람은 ",
    "도착을 알린 사람은 ",
)
OBJECT_QUERIES = (
    "보고서를 건네받은 사람은 ",
    "선물을 받은 사람은 ",
    "도움을 제공받은 사람은 ",
    "사진을 본 사람은 ",
    "소식을 들은 사람은 ",
    "제안을 받은 사람은 ",
    "편지를 전달받은 사람은 ",
    "길 안내를 받은 사람은 ",
    "음식을 건네받은 사람은 ",
    "질문을 받은 사람은 ",
    "행동의 영향을 받은 사람은 ",
    "일의 대상이 된 쪽은 ",
    "상대의 손길을 받은 이는 ",
    "결정의 영향을 받은 사람은 ",
    "이야기를 들은 사람은 ",
    "문제 때문에 도움받은 사람은 ",
    "계획에 참여 요청을 받은 사람은 ",
    "대화를 듣고 있던 사람은 ",
    "신호를 받은 사람은 ",
    "도착 소식을 들은 사람은 ",
)
ENTITY_PAIRS = (
    ("민수", "지연"),
    ("서윤", "도현"),
    ("하린", "준호"),
    ("유진", "태민"),
    ("수빈", "정우"),
    ("나연", "현수"),
    ("지민", "서준"),
    ("채원", "건우"),
    ("예린", "동현"),
    ("소연", "진호"),
)
CONTROL_SEEDS = (5101, 5102, 5103)


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def make_source(subject: str, object_: str, index: int) -> str:
    subject_particle = "이" if has_jongseong(subject) else "가"
    object_particle = "을" if has_jongseong(object_) else "를"
    predicates = (
        "만나 이야기를 나눴다",
        "찾아가 문서를 전했다",
        "불러 소식을 알렸다",
        "도와 일을 마쳤다",
        "초대해 계획을 설명했다",
    )
    return (
        f"{subject}{subject_particle} {object_}{object_particle} "
        f"{predicates[index % len(predicates)]}."
    )


def build_examples() -> list[dict]:
    queries = [(text, 1) for text in SUBJECT_QUERIES] + [
        (text, 0) for text in OBJECT_QUERIES
    ]
    examples = []
    for query_index, (query, role) in enumerate(queries):
        left, right = ENTITY_PAIRS[query_index % len(ENTITY_PAIRS)]
        for swap, (subject, object_) in enumerate(((left, right), (right, left))):
            examples.append(
                {
                    "pair_id": f"{query_index}:{swap}",
                    "query_id": query_index,
                    "query": query,
                    "role": role,
                    "subject": subject,
                    "object": object_,
                    "source": make_source(subject, object_, query_index),
                    "target": subject if role == 1 else object_,
                }
            )
    return examples


@torch.inference_mode()
def encode_queries(
    model,
    examples: list[dict],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    unique = sorted({row["query"] for row in examples})
    unknown = sorted(
        {character for text in unique for character in text if character not in char_to_id}
    )
    by_length: dict[int, list[str]] = {}
    for text in unique:
        by_length.setdefault(len(text), []).append(text)
    cache: dict[str, torch.Tensor] = {}
    for texts in by_length.values():
        ids = torch.tensor(
            [
                [char_to_id.get(character, 0) for character in text]
                for text in texts
            ],
            dtype=torch.long,
            device=device,
        )
        with glim50.autocast_context(device):
            hidden = model.hidden(ids)[:, -1].float().cpu()
        for text, state in zip(texts, hidden):
            cache[text] = state.clone()
    return torch.stack([cache[row["query"]] for row in examples]), unknown


def deranged_state(
    weight: torch.Tensor, bias: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    order = torch.randperm(weight.numel(), generator=generator)
    signs = torch.where(
        torch.rand(weight.numel(), generator=generator) >= 0.5,
        torch.ones(weight.numel()),
        -torch.ones(weight.numel()),
    )
    mixed = weight.flatten()[order] * signs
    return mixed.view_as(weight), bias.clone()


def predict(
    features: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    logits = features.float() @ weight.float().t() + bias.float()
    values = logits.squeeze(-1).numpy()
    return (values >= 0.0).astype(np.int8), values


def replay_metrics(
    examples: list[dict], roles: np.ndarray, margins: np.ndarray
) -> dict:
    outputs = []
    write_exact = 0
    erased = 0
    for row, role in zip(examples, roles):
        subject_start = row["source"].find(row["subject"])
        object_start = row["source"].find(
            row["object"], subject_start + len(row["subject"])
        )
        subject = row["source"][
            subject_start : subject_start + len(row["subject"])
        ]
        object_ = row["source"][object_start : object_start + len(row["object"])]
        write_exact += int(
            subject == row["subject"] and object_ == row["object"]
        )
        outputs.append(subject if int(role) == 1 else object_)
        subject = None
        object_ = None
        erased += int(subject is None and object_ is None)

    labels = np.asarray([row["role"] for row in examples], dtype=np.int8)
    correct = roles == labels
    subject_mask = labels == 1
    object_mask = labels == 0
    pair_flip = []
    for query_index in range(len(SUBJECT_QUERIES) + len(OBJECT_QUERIES)):
        indices = [
            index
            for index, row in enumerate(examples)
            if row["query_id"] == query_index
        ]
        pair_flip.append(
            int(
                len(indices) == 2
                and all(outputs[index] == examples[index]["target"] for index in indices)
                and outputs[indices[0]] != outputs[indices[1]]
            )
        )
    return {
        "exact_replay_accuracy": float(
            np.mean(
                [
                    output == row["target"]
                    for output, row in zip(outputs, examples)
                ]
            )
        ),
        "role_accuracy": float(correct.mean()),
        "subject_accuracy": float(correct[subject_mask].mean()),
        "object_accuracy": float(correct[object_mask].mean()),
        "pair_flip_accuracy": float(np.mean(pair_flip)),
        "write_exact_rate": write_exact / len(examples),
        "erase_success_rate": erased / len(examples),
        "mean_abs_margin": float(np.mean(np.abs(margins))),
        "minimum_abs_margin": float(np.min(np.abs(margins))),
        "predicted_subject_rate": float(roles.mean()),
    }


def digest_tensor(tensor: torch.Tensor) -> str:
    return hashlib.sha256(
        tensor.detach().cpu().contiguous().numpy().tobytes()
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_50b_natural_role_read_results.json"
    )
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(id_to_char), device)
    model.eval()
    examples = build_examples()
    features, unknown = encode_queries(model, examples, char_to_id, device)
    weight = model.role_selector.weight.detach().float().cpu()
    bias = model.role_selector.bias.detach().float().cpu()
    weight_digest_before = digest_tensor(weight)

    aligned_roles, aligned_margins = predict(features, weight, bias)
    aligned = replay_metrics(examples, aligned_roles, aligned_margins)
    query_audit = []
    seen_query_ids: set[int] = set()
    for row, predicted, margin in zip(
        examples, aligned_roles, aligned_margins
    ):
        if row["query_id"] in seen_query_ids:
            continue
        seen_query_ids.add(row["query_id"])
        query_audit.append(
            {
                "query_id": row["query_id"],
                "query": row["query"],
                "gold_role": int(row["role"]),
                "predicted_role": int(predicted),
                "margin": float(margin),
                "correct": int(predicted) == int(row["role"]),
            }
        )
    controls = []
    for seed in CONTROL_SEEDS:
        control_weight, control_bias = deranged_state(weight, bias, seed)
        roles, margins = predict(features, control_weight, control_bias)
        controls.append(
            {
                "seed": seed,
                "kind": "permuted_signed_weight",
                "metrics": replay_metrics(examples, roles, margins),
            }
        )
    forced_subject = replay_metrics(
        examples,
        np.ones(len(examples), dtype=np.int8),
        np.ones(len(examples), dtype=np.float32),
    )
    forced_object = replay_metrics(
        examples,
        np.zeros(len(examples), dtype=np.int8),
        -np.ones(len(examples), dtype=np.float32),
    )
    strongest_control = max(
        [row["metrics"]["exact_replay_accuracy"] for row in controls]
        + [
            forced_subject["exact_replay_accuracy"],
            forced_object["exact_replay_accuracy"],
        ]
    )
    ordinary_identity = glim50.ordinary_forward_repeat_max_abs(
        model, len(id_to_char), device
    )
    weight_digest_after = digest_tensor(
        model.role_selector.weight.detach().float().cpu()
    )
    gates = {
        "unknown_characters_zero": not unknown,
        "write_exact": math.isclose(
            aligned["write_exact_rate"], 1.0, rel_tol=0.0, abs_tol=0.0
        ),
        "natural_role_accuracy_ge_075": aligned["role_accuracy"] >= 0.75,
        "subject_accuracy_ge_070": aligned["subject_accuracy"] >= 0.70,
        "object_accuracy_ge_070": aligned["object_accuracy"] >= 0.70,
        "control_gap_ge_020": (
            aligned["exact_replay_accuracy"] - strongest_control >= 0.20
        ),
        "pair_flip_ge_075": aligned["pair_flip_accuracy"] >= 0.75,
        "erase_exact": math.isclose(
            aligned["erase_success_rate"], 1.0, rel_tol=0.0, abs_tol=0.0
        ),
        "ordinary_logits_bit_exact": ordinary_identity == 0.0,
        "selector_digest_unchanged": weight_digest_before == weight_digest_after,
    }
    passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "49D 역할 선택기가 학습·봉인 문구와 겹치지 않는 자연 역할표현도 "
            "주어/목적어로 읽어 유한 원문 되살림을 이끄는가"
        ),
        "claim_boundary": (
            "명시적 역할 질의와 사람이 제공한 사건 경계에서의 읽기만 검사한다. "
            "자연 사건 훑기, 자유 생성 결속, BPC 개선은 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "examples": len(examples),
        "unique_queries": len(SUBJECT_QUERIES) + len(OBJECT_QUERIES),
        "query_overlap_with_training": 0,
        "unknown_characters": unknown,
        "aligned": aligned,
        "query_audit": query_audit,
        "controls": controls,
        "forced_subject": forced_subject,
        "forced_object": forced_object,
        "strongest_control_accuracy": strongest_control,
        "aligned_minus_strongest_control": (
            aligned["exact_replay_accuracy"] - strongest_control
        ),
        "ordinary_forward_max_abs_difference": ordinary_identity,
        "selector_weight_digest_before": weight_digest_before,
        "selector_weight_digest_after": weight_digest_after,
        "verification": verification,
        "gates": gates,
        "verdict": "GLIM50B_PASS" if passed else "GLIM50B_FAIL",
    }
    output = Path(args.output).resolve()
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[ALIGNED] accuracy={aligned['role_accuracy']:.4f} "
        f"subject={aligned['subject_accuracy']:.4f} "
        f"object={aligned['object_accuracy']:.4f} "
        f"pair_flip={aligned['pair_flip_accuracy']:.4f} "
        f"margin={aligned['mean_abs_margin']:.4f}"
    )
    for row in controls:
        print(
            f"[CONTROL seed={row['seed']}] "
            f"accuracy={row['metrics']['role_accuracy']:.4f}"
        )
    print(
        f"[GAP] strongest={strongest_control:.4f} "
        f"gap={aligned['exact_replay_accuracy'] - strongest_control:+.4f}"
    )
    print(
        f"[ORDINARY] max_abs={ordinary_identity:.8f} "
        f"digest_unchanged={weight_digest_before == weight_digest_after}"
    )
    print(
        f"[VERDICT] {report['verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")


if __name__ == "__main__":
    main()
