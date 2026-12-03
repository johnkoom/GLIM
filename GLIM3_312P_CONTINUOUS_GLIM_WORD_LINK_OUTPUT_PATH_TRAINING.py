#!/usr/bin/env python3
"""GLIM3 312P: 연속 GLIM58 낱말연결을 101 실제 출력경로에 직접 학습한다."""

from __future__ import annotations

import collections
import gc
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
import GLIM3_310Q_WORD_TARGET_ROLE_LAYER_DIRECT_TRAINING as g310


카드 = Path("GLIM3_312P_연속글몸_낱말연결_출력경로학습카드.md")
결과 = Path("glim3_312p_continuous_glim_word_link_output_path_training_results.json")
캐시 = Path("glim3_307a_external4k_exact_cache.json")
외부시작 = 3_200_000
학습문단 = 400
시험문단 = 400
학습사건수 = 512
시험질의수 = 100
문맥글자수 = 96
묶음 = 2
학습률 = 8e-4
감쇠 = 0.01
씨앗 = 312_001
생성프롬프트 = "의미는 단어와 단어 사이의 연결에서"


def 예측가능(word: str, char2idx) -> bool:
    return bool(word) and all(char2idx.get(char, 0) != 0 for char in word)


def 문맥자르기(prefix: str) -> str:
    prefix = prefix[-문맥글자수:]
    if not prefix:
        raise AssertionError("빈 낱말 문맥")
    return prefix


def 학습사건만들기(rows, word_to_address, word_id, surface, labels, groups,
              label_map, char2idx):
    rng = np.random.default_rng(씨앗 + 10)
    raw = []
    for digest, words in rows:
        for target_index in range(1, len(words)):
            source_word = words[target_index - 1]
            target_word = words[target_index]
            source = word_to_address.get(source_word)
            target = word_to_address.get(target_word)
            if source not in word_id or target not in word_id:
                continue
            target_id = word_id[target]
            shuffled_id = int(label_map[target_id])
            if shuffled_id == target_id:
                continue
            shuffled_word = surface[shuffled_id]
            if not 예측가능(target_word, char2idx) or not 예측가능(shuffled_word, char2idx):
                continue
            pool = [
                int(index) for index in groups[int(labels[target_id])]
                if int(index) not in (target_id, shuffled_id)
                and 예측가능(surface[int(index)], char2idx)
            ]
            if not pool:
                continue
            negative_id = pool[int(rng.integers(0, len(pool)))]
            prefix = 문맥자르기(" ".join(words[:target_index]) + " ")
            raw.append({
                "digest": digest,
                "source": source,
                "target": target,
                "prefix": prefix,
                "actual": target_word,
                "shuffled": shuffled_word,
                "negative": surface[negative_id],
            })
    order = rng.permutation(len(raw))
    chosen = [raw[int(index)] for index in order[:학습사건수]]
    return chosen, {"raw_events": len(raw), "chosen_events": len(chosen)}


def 글몸묶기(texts, device, frame_cache):
    maximum = max(len(text) for text in texts)
    frames = torch.zeros(
        (len(texts), maximum, k104.g101.TOTAL_BITS), dtype=torch.float32, device=device
    )
    for row, text in enumerate(texts):
        values = []
        for char in text:
            if char not in frame_cache:
                frame_cache[char] = np.asarray(
                    k104.g101.build_glim_frame(char), dtype=np.float32
                )
            values.append(frame_cache[char])
        frames[row, :len(values)] = torch.from_numpy(np.stack(values)).to(device)
    return frames


def 낱말비용(logits, row, prefix_length, word, char2idx):
    start = prefix_length - 1
    targets = torch.tensor(
        [char2idx[char] for char in word], dtype=torch.long, device=logits.device
    )
    selected = logits[row, start:start + len(word)]
    if selected.size(0) != len(word):
        raise AssertionError("낱말 출력구간 길이 불일치")
    return F.cross_entropy(selected, targets, reduction="mean")


def 묶음손실(model, local, char2idx, device, frame_cache, arm):
    actual_texts = [item["prefix"] + item["actual"] for item in local]
    if arm == "표지뒤섞기":
        positive_words = [item["shuffled"] for item in local]
    else:
        positive_words = [item["actual"] for item in local]
    positive_texts = [item["prefix"] + word for item, word in zip(local, positive_words)]
    negative_texts = [item["prefix"] + item["negative"] for item in local]
    texts = actual_texts + positive_texts + negative_texts
    frames = 글몸묶기(texts, device, frame_cache)
    logits = model.forward_frames(frames)

    targets = torch.full(
        (len(texts), logits.size(1) - 1), -100, dtype=torch.long, device=device
    )
    for row, text in enumerate(actual_texts):
        ids = [char2idx.get(char, -100) for char in text[1:]]
        targets[row, :len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
    char_loss = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100
    )

    semantic_loss = torch.zeros((), device=device)
    if arm != "글자전용":
        losses = []
        base = len(local)
        for index, item in enumerate(local):
            positive = 낱말비용(
                logits, base + index, len(item["prefix"]), positive_words[index], char2idx
            )
            negative = 낱말비용(
                logits, 2 * base + index, len(item["prefix"]), item["negative"], char2idx
            )
            losses.append(F.softplus(positive - negative))
        semantic_loss = torch.stack(losses).mean()
    return char_loss, semantic_loss


def 학습팔(name, events, device):
    k104.seed_all(씨앗)
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    role = g310.학습대상켜기(model)
    frozen_before = g310.매개변수해시(model, include_role=False)
    role_before = g310.매개변수해시(model, include_role=True)
    signs_before = torch.sign(role.weight.detach()).cpu().numpy()
    optimizer = torch.optim.AdamW(role.parameters(), lr=학습률, weight_decay=감쇠)
    order = np.random.default_rng(씨앗 + 20).permutation(len(events))
    frame_cache = {}
    semantic_history = []
    char_history = []
    first_gradient = 0.0
    model.train()
    for start in range(0, len(order), 묶음):
        local = [events[int(index)] for index in order[start:start + 묶음]]
        optimizer.zero_grad(set_to_none=True)
        char_loss, semantic_loss = 묶음손실(
            model, local, char2idx, device, frame_cache, name
        )
        if name != "글자전용" and first_gradient == 0.0:
            gradients = torch.autograd.grad(
                semantic_loss, tuple(role.parameters()), retain_graph=True, allow_unused=True
            )
            first_gradient = float(sum(
                gradient.detach().abs().sum().item()
                for gradient in gradients if gradient is not None
            ))
        loss = char_loss + semantic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} 비유한 학습손실")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(role.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in role.parameters():
                parameter.clamp_(-1, 1)
        char_history.append(float(char_loss.detach().cpu()))
        if name != "글자전용":
            semantic_history.append(float(semantic_loss.detach().cpu()))

    model.eval()
    signs_after = torch.sign(role.weight.detach()).cpu().numpy()
    tenth = max(1, len(semantic_history) // 10)
    audit = {
        "events": len(events),
        "steps": math.ceil(len(events) / 묶음),
        "backward_calls": math.ceil(len(events) / 묶음),
        "optimizer_steps": math.ceil(len(events) / 묶음),
        "semantic_enabled": name != "글자전용",
        "first_semantic_gradient_l1": first_gradient,
        "semantic_loss_first_10pct": (
            float(np.mean(semantic_history[:tenth])) if semantic_history else None
        ),
        "semantic_loss_last_10pct": (
            float(np.mean(semantic_history[-tenth:])) if semantic_history else None
        ),
        "char_loss_mean": float(np.mean(char_history)),
        "role_sign_change_rate": float(np.mean(signs_before != signs_after)),
        "role_digest_before": role_before,
        "role_digest_after": g310.매개변수해시(model, include_role=True),
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": g310.매개변수해시(model, include_role=False),
        "anchor": anchor,
    }
    return model, char2idx, idx2char, audit


@torch.inference_mode()
def 후보비용들(model, prefix, words, char2idx, device, frame_cache):
    texts = [prefix + word for word in words]
    frames = 글몸묶기(texts, device, frame_cache)
    logits = model.forward_frames(frames)
    values = [
        float(낱말비용(logits, index, len(prefix), word, char2idx).cpu())
        for index, word in enumerate(words)
    ]
    return values


@torch.inference_mode()
def 시험선택(model, queries, test_words, surface_by_address, char2idx, device):
    test_by_digest = dict(test_words)
    frame_cache = {}
    choices = []
    targets = []
    groups = []
    oov_queries = 0
    for digest, pair_index, _source, target, candidates in queries:
        words = test_by_digest[digest]
        prefix = 문맥자르기(" ".join(words[:pair_index + 1]) + " ")
        candidate_words = [surface_by_address[word] for word in candidates]
        if not all(예측가능(word, char2idx) for word in candidate_words):
            oov_queries += 1
            continue
        costs = 후보비용들(model, prefix, candidate_words, char2idx, device, frame_cache)
        best = min(costs)
        leaders = [index for index, value in enumerate(costs) if value == best]
        choice = candidates[leaders[0]] if len(leaders) == 1 else None
        choices.append(choice)
        targets.append(target)
        groups.append(digest)
    return choices, targets, groups, {
        "executed": len(choices),
        "oov_queries": oov_queries,
        "activation_rate": sum(choice is not None for choice in choices) / max(1, len(choices)),
    }


def 생성(model, char2idx, idx2char, device):
    id_to_char = {index: char for index, char in idx2char.items() if char != "<UNK>"}
    return generator101.generate(
        model, 생성프롬프트, char2idx, id_to_char, device,
        max_new=80, temperature=0.85, top_k=40, seed=3121,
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
    surface = list(original_vocabulary)
    surface_by_address = dict(zip(vocabulary, surface))
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, word_id)
    test_seen = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, 시험질의수, 씨앗 + 1
    )

    device = k104.configure_device(False)
    baseline, probe, char2idx, idx2char, frame_table, baseline_anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    path_equivalence = g307.원시경로동치감사(baseline, char2idx, device)
    address_roundtrip = sum(
        g300.토큰복원(address) != word for address, word in zip(vocabulary, surface)
    )
    address_collisions = len(vocabulary) - len(set(vocabulary))
    labels, groups = g306.빈도층들(vocabulary, frequency)
    label_map, label_fixed = g306.빈도층뒤섞기(groups, len(vocabulary), 씨앗 + 2)
    events, event_audit = 학습사건만들기(
        train_words, word_to_address, word_id, surface, labels, groups,
        label_map, char2idx,
    )
    if len(events) < 학습사건수:
        raise RuntimeError(f"학습사건 부족: {len(events)} < {학습사건수}")
    train_windows = g310.창만들기(train_words, word_to_address, word_id, char2idx)
    test_windows = g310.창만들기(test_words, word_to_address, word_id, char2idx)

    baseline_bpc = g310.bpc평가(baseline, test_windows, device)
    baseline_choices, semantic_targets, sentence_groups, baseline_semantic = 시험선택(
        baseline, queries, test_words, surface_by_address, char2idx, device
    )
    baseline_generation = 생성(baseline, char2idx, idx2char, device)
    del baseline
    gc.collect()
    torch.cuda.empty_cache()

    arms = {}
    for name in ("주력", "표지뒤섞기", "글자전용"):
        model, local_char2idx, local_idx2char, learning = 학습팔(name, events, device)
        choices, targets, local_groups, semantic_audit = 시험선택(
            model, queries, test_words, surface_by_address, local_char2idx, device
        )
        if targets != semantic_targets or local_groups != sentence_groups:
            raise AssertionError("팔 사이 유효 시험질의 정렬 불일치")
        arms[name] = {
            "learning": learning,
            "choices": choices,
            "semantic_audit": semantic_audit,
            "bpc": g310.bpc평가(model, test_windows, device),
            "generation": 생성(model, local_char2idx, local_idx2char, device),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    # 시험선택이 OOV 질의를 건너뛸 수 있으므로 유효 질의 순서를 다시 만든다.
    valid_queries = []
    for query in queries:
        digest, pair_index, source, target, candidates = query
        if all(예측가능(surface_by_address[word], char2idx) for word in candidates):
            valid_queries.append(query)
    if [query[3] for query in valid_queries] != semantic_targets:
        raise AssertionError("CCTC와 출력경로 질의 정렬 불일치")
    cctc_choices = []
    for _digest, _pair_index, source, _target, candidates in valid_queries:
        maps = g271.contribution_maps(graph, source, candidates)
        scores = g271.scores_from_maps(maps, candidates)
        cctc_choices.append(g271.unique_positive(scores, candidates))

    outcomes = {
        "동결시작": [int(choice == target) for choice, target in zip(baseline_choices, semantic_targets)],
        "CCTC": [int(choice == target) for choice, target in zip(cctc_choices, semantic_targets)],
    }
    for name, arm in arms.items():
        outcomes[name] = [
            int(choice == target) for choice, target in zip(arm["choices"], semantic_targets)
        ]
    accuracy = {
        name: 100.0 * sum(values) / max(1, len(values)) for name, values in outcomes.items()
    }
    controls = ("동결시작", "표지뒤섞기", "글자전용")
    strongest = max(controls, key=lambda name: (accuracy[name], name))
    bootstrap = g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, 씨앗 + 900, reps=5_000
    )
    control_choices = {
        "동결시작": baseline_choices,
        "표지뒤섞기": arms["표지뒤섞기"]["choices"],
        "글자전용": arms["글자전용"]["choices"],
    }
    differences = {
        name: sum(a != b for a, b in zip(arms["주력"]["choices"], values))
              / max(1, len(semantic_targets))
        for name, values in control_choices.items()
    }
    main_learning = arms["주력"]["learning"]
    mechanism_gates = {
        "S1_integrity": (
            split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_roundtrip == 0
            and address_collisions == 0
            and all(path_equivalence.values())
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
        "S7_main_differs_controls_ge_20pct": all(value >= 0.20 for value in differences.values()),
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
        "code_version": "GLIM3_312P_CONTINUOUS_GLIM_WORD_LINK_OUTPUT_PATH_TRAINING_V1",
        "verdict": (
            "GLIM3_312P_CONTINUOUS_GLIM_WORD_LINK_OUTPUT_PATH_PREFLIGHT_PASS"
            if passed else "GLIM3_312P_CONTINUOUS_GLIM_WORD_LINK_OUTPUT_PATH_PREFLIGHT_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "train_events": len(events),
            "queries": len(semantic_targets),
            "context_characters": 문맥글자수,
            "batch_size": 묶음,
            "learning_rate": 학습률,
            "weight_decay": 감쇠,
            "trained_parameters": "context_layers.5.role_projection only",
            "backprop_used": True,
            "packed_xnor_executed": 0,
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "events": event_audit,
            "path_equivalence": path_equivalence,
            "address_roundtrip_errors": address_roundtrip,
            "address_collisions": address_collisions,
            "label_derangement_fixed_words": label_fixed,
            "baseline_anchor": baseline_anchor,
            "baseline_semantic": baseline_semantic,
        },
        "accuracy_percent": accuracy,
        "strongest_control": strongest,
        "choice_difference_rates": differences,
        "bootstrap_vs_strongest_control": bootstrap,
        "bpc": {"동결시작": baseline_bpc, **{name: arm["bpc"] for name, arm in arms.items()}},
        "learning": {name: arm["learning"] for name, arm in arms.items()},
        "generation": {
            "동결시작": baseline_generation,
            **{name: arm["generation"] for name, arm in arms.items()},
        },
        "mechanism_gates": mechanism_gates,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "card_sha256": g310.파일해시(카드),
            "code_sha256": g310.파일해시(Path(__file__)),
            "checkpoint_sha256": g310.파일해시(Path(k104.DEFAULT_CHECKPOINT)),
            "cache_sha256": g310.파일해시(캐시),
        },
        "claim_boundary": [
            "역전파·AdamW를 쓴 의미학습 표적 발판이며 최종 무역전파 학습으로 주장하지 않는다.",
            "외부 400/400 축소판이며 전체코퍼스·전역논리·packed-XNOR를 증명하지 않는다.",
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
        "choice_difference_rates": result["choice_difference_rates"],
        "bpc": result["bpc"],
        "mechanism_gates": result["mechanism_gates"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
