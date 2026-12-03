#!/usr/bin/env python3
"""GLIM3 310Q: GLIM 낱말목표로 101 마지막 역할조립층을 직접 보조학습한다."""

from __future__ import annotations

import collections
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as generator101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as external_contract
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306
import GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING as g307


카드 = Path("GLIM3_310Q_GLIM낱말목표_역할조립층_직접학습카드.md")
결과 = Path("glim3_310q_word_target_role_layer_direct_training_results.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
학습문단 = 400
시험문단 = 400
문맥길이 = 256
묶음 = 2
학습률 = 8e-4
감쇠 = 0.01
질의상한 = 100
숨은폭 = 64
문맥나눗셈 = 32.0
여백 = 1.0
씨앗 = 310_001
생성프롬프트 = "의미는 단어와 단어 사이의 연결에서"


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 매개변수해시(model, include_role: bool) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        is_role = name.startswith("context_layers.5.role_projection.")
        if is_role != include_role:
            continue
        digest.update(name.encode("utf-8"))
        array = parameter.detach().cpu().contiguous().numpy()
        digest.update(array.tobytes())
    return digest.hexdigest().upper()


def 창만들기(rows, word_to_address, word_id, char2idx):
    frame_cache = {}
    windows = []
    for digest, words in rows:
        text, positions, targets, _pair_indices = g306.문장본문과사건(
            words, word_to_address, word_id
        )
        if len(text) < 2:
            continue
        for start in range(0, len(text) - 1, 문맥길이):
            end = min(start + 문맥길이, len(text) - 1)
            if end <= start:
                continue
            chars = text[start:end]
            frames = []
            for char in chars:
                if char not in frame_cache:
                    frame_cache[char] = np.asarray(
                        k104.g101.build_glim_frame(char), dtype=np.float32
                    )
                frames.append(frame_cache[char])
            char_targets = np.asarray(
                [char2idx.get(char, -100) for char in text[start + 1 : end + 1]],
                dtype=np.int64,
            )
            semantic_positions = []
            semantic_targets = []
            for position, target in zip(positions, targets):
                if start <= position < end:
                    semantic_positions.append(position - start)
                    semantic_targets.append(target)
            windows.append({
                "digest": digest,
                "frames": np.stack(frames),
                "char_targets": char_targets,
                "semantic_positions": np.asarray(semantic_positions, dtype=np.int64),
                "semantic_targets": np.asarray(semantic_targets, dtype=np.int64),
            })
    return windows


def 묶기(local, device):
    maximum = max(len(item["frames"]) for item in local)
    frames = torch.zeros(
        (len(local), maximum, k104.g101.TOTAL_BITS), dtype=torch.float32, device=device
    )
    targets = torch.full(
        (len(local), maximum), -100, dtype=torch.long, device=device
    )
    batch_indices = []
    time_indices = []
    semantic_targets = []
    for row, item in enumerate(local):
        length = len(item["frames"])
        frames[row, :length] = torch.from_numpy(item["frames"]).to(device)
        targets[row, :length] = torch.from_numpy(item["char_targets"]).to(device)
        batch_indices.extend([row] * len(item["semantic_positions"]))
        time_indices.extend(item["semantic_positions"].tolist())
        semantic_targets.extend(item["semantic_targets"].tolist())
    return (
        frames,
        targets,
        torch.tensor(batch_indices, dtype=torch.long, device=device),
        torch.tensor(time_indices, dtype=torch.long, device=device),
        np.asarray(semantic_targets, dtype=np.int32),
    )


def 빈도층음성(targets, groups, seed):
    rng = np.random.default_rng(seed)
    group_by_word = np.empty(max(max(rows) for rows in groups.values()) + 1, dtype=np.int16)
    for label, rows in groups.items():
        group_by_word[rows] = label
    negatives = np.full(len(targets), -1, dtype=np.int32)
    for index, target in enumerate(targets):
        rows = groups[int(group_by_word[target])]
        if len(rows) < 2:
            continue
        chosen = int(rows[rng.integers(0, len(rows))])
        while chosen == target:
            chosen = int(rows[rng.integers(0, len(rows))])
        negatives[index] = chosen
    return negatives


def 학습대상켜기(model):
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    role = model.context_layers[-1].role_projection
    for parameter in role.parameters():
        parameter.requires_grad_(True)
    return role


def 학습팔(
    name,
    windows,
    codes64,
    groups,
    label_map,
    a_tensor,
    device,
    semantic_enabled,
):
    k104.seed_all(씨앗)
    model, probe, char2idx, idx2char, _frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, _frame_table
    role = 학습대상켜기(model)
    frozen_before = 매개변수해시(model, include_role=False)
    role_before = 매개변수해시(model, include_role=True)
    weight_sign_before = torch.sign(role.weight.detach()).cpu().numpy()
    optimizer = torch.optim.AdamW(role.parameters(), lr=학습률, weight_decay=감쇠)
    order = np.random.default_rng(씨앗 + 10).permutation(len(windows))
    semantic_history = []
    char_history = []
    semantic_events = 0
    first_semantic_gradient = 0.0
    model.train()
    for batch_number, start in enumerate(range(0, len(order), 묶음)):
        indices = order[start : start + 묶음]
        local = [windows[int(index)] for index in indices]
        frames, char_targets, rows, times, semantic_targets = 묶기(local, device)
        optimizer.zero_grad(set_to_none=True)
        logits, states = model.forward_frames(frames, return_states=True)
        char_loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), char_targets.reshape(-1), ignore_index=-100
        )
        semantic_loss = torch.zeros((), device=device)
        if semantic_enabled and len(semantic_targets):
            positive_ids = (
                label_map[semantic_targets] if name == "표지뒤섞기" else semantic_targets
            )
            negative_ids = 빈도층음성(
                positive_ids, groups, 씨앗 + 1000 + batch_number
            )
            valid_np = negative_ids >= 0
            if np.any(valid_np):
                valid = torch.from_numpy(valid_np).to(device)
                selected = states[rows, times][valid]
                positive_ids = positive_ids[valid_np]
                negative_ids = negative_ids[valid_np]
                q = k104.g101.hard_sign((selected @ a_tensor.T) / 문맥나눗셈)
                positive = codes64[torch.from_numpy(positive_ids).to(device)]
                negative = codes64[torch.from_numpy(negative_ids).to(device)]
                positive_score = (q * positive).sum(dim=1) / 숨은폭
                negative_score = (q * negative).sum(dim=1) / 숨은폭
                semantic_loss = F.relu(여백 - positive_score + negative_score).mean()
                semantic_events += int(valid_np.sum())
                if first_semantic_gradient == 0.0:
                    gradients = torch.autograd.grad(
                        semantic_loss, tuple(role.parameters()), retain_graph=True, allow_unused=True
                    )
                    first_semantic_gradient = float(sum(
                        gradient.detach().abs().sum().item()
                        for gradient in gradients if gradient is not None
                    ))
        loss = char_loss + semantic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} 비유한 손실")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(role.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in role.parameters():
                parameter.clamp_(-1, 1)
        char_history.append(float(char_loss.detach().cpu()))
        if semantic_enabled and len(semantic_targets):
            semantic_history.append(float(semantic_loss.detach().cpu()))
        del frames, char_targets, rows, times, logits, states, loss

    model.eval()
    frozen_after = 매개변수해시(model, include_role=False)
    role_after = 매개변수해시(model, include_role=True)
    weight_sign_after = torch.sign(role.weight.detach()).cpu().numpy()
    sign_change = float(np.mean(weight_sign_before != weight_sign_after))
    tenth = max(1, len(semantic_history) // 10)
    audit = {
        "windows": len(windows),
        "steps": math.ceil(len(windows) / 묶음),
        "semantic_events": semantic_events,
        "semantic_enabled": semantic_enabled,
        "first_semantic_gradient_l1": first_semantic_gradient,
        "semantic_loss_first_10pct": (
            float(np.mean(semantic_history[:tenth])) if semantic_history else None
        ),
        "semantic_loss_last_10pct": (
            float(np.mean(semantic_history[-tenth:])) if semantic_history else None
        ),
        "char_loss_mean": float(np.mean(char_history)),
        "role_sign_change_rate": sign_change,
        "role_digest_before": role_before,
        "role_digest_after": role_after,
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": frozen_after,
        "backward_calls": math.ceil(len(windows) / 묶음),
        "optimizer_steps": math.ceil(len(windows) / 묶음),
        "anchor": anchor,
    }
    return model, char2idx, idx2char, audit


@torch.inference_mode()
def bpc평가(model, windows, device, limit=64):
    losses = []
    tokens = 0
    for start in range(0, min(len(windows), limit), 묶음):
        local = windows[start : min(start + 묶음, limit)]
        frames, char_targets, _rows, _times, _semantic_targets = 묶기(local, device)
        logits = model.forward_frames(frames)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)),
            char_targets.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        count = int((char_targets != -100).sum().item())
        losses.append(float(loss.cpu()))
        tokens += count
    ce = sum(losses) / max(1, tokens)
    return {"ce": ce, "bpc": ce / math.log(2), "tokens": tokens}


@torch.inference_mode()
def 의미선택(model, queries, test_words, word_to_address, word_id, codes64_np, a_np, device):
    wanted = collections.defaultdict(list)
    test_by_digest = dict(test_words)
    query_positions = {}
    for digest, pair_index, _source, _target, _candidates in queries:
        words = test_by_digest[digest]
        _text, positions, _targets, pair_indices = g306.문장본문과사건(
            words, word_to_address, word_id
        )
        pair_to_char = dict(zip(pair_indices, positions))
        if pair_index in pair_to_char:
            position = pair_to_char[pair_index]
            wanted[digest].append(position)
            query_positions[(digest, pair_index)] = position
    states, _targets, keys, audit = g307.원시상태추출(
        test_words, word_to_address, word_id, model, device, 8, wanted
    )
    by_key = dict(zip(keys, states))
    choices = []
    targets = []
    groups = []
    active = 0
    for digest, pair_index, _source, target, candidates in queries:
        position = query_positions.get((digest, pair_index))
        state = by_key.get((digest, position)) if position is not None else None
        if state is None:
            continue
        q = np.where(a_np.astype(np.int32) @ state.astype(np.int32) >= 0, 1, -1)
        candidate_ids = np.asarray([word_id[word] for word in candidates], dtype=np.int32)
        scores = codes64_np[candidate_ids].astype(np.int32) @ q.astype(np.int32)
        maximum = int(scores.max())
        leaders = np.flatnonzero(scores == maximum)
        choice = candidates[int(leaders[0])] if len(leaders) == 1 else None
        choices.append(choice)
        targets.append(target)
        groups.append(digest)
        active += int(choice is not None)
    return choices, targets, groups, {
        **audit,
        "executed": len(choices),
        "activation_rate": active / max(1, len(choices)),
    }


def 생성(model, char2idx, idx2char, device):
    id_to_char = {
        index: char for index, char in idx2char.items() if char != "<UNK>"
    }
    return generator101.generate(
        model, 생성프롬프트, char2idx, id_to_char, device,
        max_new=80, temperature=0.85, top_k=40, seed=3101,
    )


def 실행():
    started = time.perf_counter()
    external_contract.외부시작 = 외부시작
    g307.외부캐시 = 캐시
    all_train, all_test, split = g307.외부4천저메모리()
    train_words = all_train[:학습문단]
    test_words = all_test[:시험문단]
    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, word_id)
    test_seen = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, 질의상한, 씨앗 + 1
    )

    device = k104.configure_device(False)
    baseline, _probe, char2idx, idx2char, _frame_table, baseline_anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del _probe, _frame_table
    path_equivalence = g307.원시경로동치감사(baseline, char2idx, device)
    codes512, glyph_audit = g307.글몸열코드(baseline, original_vocabulary, device)
    a_np = g307.walsh배선(숨은폭, codes512.shape[1], 1)
    b_np = g307.walsh배선(숨은폭, codes512.shape[1], 2)
    codes64_np = np.where(codes512.astype(np.int32) @ b_np.astype(np.int32).T >= 0, 1, -1).astype(np.int8)
    codes64 = torch.from_numpy(codes64_np).to(device=device, dtype=torch.float32)
    a_tensor = torch.from_numpy(a_np).to(device=device, dtype=torch.float32)
    labels, groups = g306.빈도층들(vocabulary, frequency)
    label_map, label_fixed = g306.빈도층뒤섞기(groups, len(vocabulary), 씨앗 + 2)
    train_windows = 창만들기(train_words, word_to_address, word_id, char2idx)
    test_windows = 창만들기(test_words, word_to_address, word_id, char2idx)

    baseline_bpc = bpc평가(baseline, test_windows, device)
    baseline_choices, semantic_targets, sentence_groups, baseline_semantic_audit = 의미선택(
        baseline, queries, test_words, word_to_address, word_id, codes64_np, a_np, device
    )
    baseline_generation = 생성(baseline, char2idx, idx2char, device)
    del baseline
    gc.collect()
    torch.cuda.empty_cache()

    arms = {}
    for name, semantic_enabled in (("주력", True), ("표지뒤섞기", True), ("글자전용", False)):
        model, local_char2idx, local_idx2char, learning = 학습팔(
            name, train_windows, codes64, groups, label_map, a_tensor, device, semantic_enabled
        )
        bpc = bpc평가(model, test_windows, device)
        choices, targets, groups_by_sentence, semantic_audit = 의미선택(
            model, queries, test_words, word_to_address, word_id, codes64_np, a_np, device
        )
        if targets != semantic_targets or groups_by_sentence != sentence_groups:
            raise AssertionError("팔 사이 시험질의 정렬 불일치")
        arms[name] = {
            "learning": learning,
            "bpc": bpc,
            "choices": choices,
            "semantic_audit": semantic_audit,
            "generation": 생성(model, local_char2idx, local_idx2char, device),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    outcomes = {
        "동결시작": [int(choice == target) for choice, target in zip(baseline_choices, semantic_targets)]
    }
    for name, arm in arms.items():
        outcomes[name] = [
            int(choice == target) for choice, target in zip(arm["choices"], semantic_targets)
        ]
    accuracy = {
        name: 100.0 * sum(values) / max(1, len(values)) for name, values in outcomes.items()
    }
    controls = ["동결시작", "표지뒤섞기", "글자전용"]
    strongest = max(controls, key=lambda name: (accuracy[name], name))
    bootstrap = g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, 씨앗 + 900, reps=5_000
    )
    choice_difference = {
        name: sum(a != b for a, b in zip(arms["주력"]["choices"],
                                         baseline_choices if name == "동결시작" else arms[name]["choices"]))
              / max(1, len(semantic_targets))
        for name in controls
    }
    main_learning = arms["주력"]["learning"]
    mechanism_gates = {
        "S1_integrity": (
            split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and all(path_equivalence.values())
            and glyph_audit["collisions"] == 0
        ),
        "S2_direct_unseen_queries_ge_50": len(semantic_targets) >= 50,
        "S3_main_semantic_loss_decreased": (
            main_learning["semantic_loss_last_10pct"]
            < main_learning["semantic_loss_first_10pct"]
        ),
        "S4_semantic_gradient_positive": main_learning["first_semantic_gradient_l1"] > 0,
        "S5_role_sign_change_ge_0_1pct": main_learning["role_sign_change_rate"] >= 0.001,
        "S6_only_role_changed": all(
            arm["learning"]["frozen_digest_before"] == arm["learning"]["frozen_digest_after"]
            for arm in arms.values()
        ),
        "S7_main_differs_controls_ge_20pct": all(
            choice_difference[name] >= 0.20 for name in controls
        ),
    }
    performance_gates = {
        "P1_gain_over_strongest_control_ge_5pp": accuracy["주력"] - accuracy[strongest] >= 5.0,
        "P2_bootstrap_ci_low_gt_zero": bootstrap["ci95"][0] > 0,
        "P3_main_above_chance": accuracy["주력"] > 12.5,
        "P4_bpc_not_worse_than_char_only_0005": (
            arms["주력"]["bpc"]["bpc"] <= arms["글자전용"]["bpc"]["bpc"] + 0.0005
        ),
        "P5_bpc_not_worse_than_frozen_002": (
            arms["주력"]["bpc"]["bpc"] <= baseline_bpc["bpc"] + 0.02
        ),
    }
    passed = all(mechanism_gates.values()) and all(performance_gates.values())
    payload = {
        "code_version": "GLIM3_310Q_WORD_TARGET_ROLE_LAYER_DIRECT_TRAINING_V1",
        "verdict": (
            "GLIM3_310Q_WORD_TARGET_ROLE_LAYER_DIRECT_TRAINING_PREFLIGHT_PASS"
            if passed else "GLIM3_310Q_WORD_TARGET_ROLE_LAYER_DIRECT_TRAINING_PREFLIGHT_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "train_windows": len(train_windows),
            "test_windows": len(test_windows),
            "queries": len(semantic_targets),
            "context_length": 문맥길이,
            "batch_size": 묶음,
            "learning_rate": 학습률,
            "weight_decay": 감쇠,
            "semantic_width": 숨은폭,
            "context_power_of_two_divisor": 문맥나눗셈,
            "semantic_margin": 여백,
            "trained_parameters": "context_layers.5.role_projection only",
            "backprop_used": True,
            "packed_xnor_executed": 0,
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "path_equivalence": path_equivalence,
            "glyph_code": glyph_audit,
            "label_derangement_fixed_words": label_fixed,
            "baseline_anchor": baseline_anchor,
            "baseline_semantic": baseline_semantic_audit,
        },
        "accuracy_percent": accuracy,
        "strongest_control": strongest,
        "choice_difference_rates": choice_difference,
        "bootstrap_vs_strongest_control": bootstrap,
        "bpc": {
            "동결시작": baseline_bpc,
            **{name: arm["bpc"] for name, arm in arms.items()},
        },
        "learning": {name: arm["learning"] for name, arm in arms.items()},
        "generation": {
            "동결시작": baseline_generation,
            **{name: arm["generation"] for name, arm in arms.items()},
        },
        "mechanism_gates": mechanism_gates,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__)),
            "checkpoint_sha256": 파일해시(Path(k104.DEFAULT_CHECKPOINT)),
            "cache_sha256": 파일해시(캐시),
        },
        "claim_boundary": [
            "역전파를 쓴 의미정렬 발판이며 최종 무역전파 학습으로 주장하지 않는다.",
            "축소 외부판이며 전체 1%·자유생성 전역논리·packed-XNOR를 증명하지 않는다.",
        ],
    }
    g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행()
    print(json.dumps({
        "verdict": result["verdict"],
        "configuration": result["configuration"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "bpc": result["bpc"],
        "mechanism_gates": result["mechanism_gates"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
