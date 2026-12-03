#!/usr/bin/env python3
"""GLIM3 313P: 낱말연결로 기존 글몸 출력 연상값만 직접 학습한다."""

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

import GLIM3_312P_CONTINUOUS_GLIM_WORD_LINK_OUTPUT_PATH_TRAINING as g312


카드 = Path("GLIM3_313P_낱말연결_글몸출력연상값학습카드.md")
결과 = Path("glim3_313p_word_link_glyph_output_associative_value_training_results.json")
선택이름 = "output_register.semantic_xor_mask"


def 매개변수해시(model, selected: bool) -> str:
    digest = hashlib.sha256()
    for name, parameter in model.named_parameters():
        if (name == 선택이름) != selected:
            continue
        digest.update(name.encode("utf-8"))
        digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest().upper()


def 학습대상켜기(model):
    chosen = None
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name == 선택이름)
        if name == 선택이름:
            chosen = parameter
    if chosen is None:
        raise AssertionError("출력 글몸 연상값을 찾지 못함")
    return chosen


def 학습팔(name, events, device):
    g312.k104.seed_all(g312.씨앗)
    model, probe, char2idx, idx2char, frame_table, anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    selected = 학습대상켜기(model)
    frozen_before = 매개변수해시(model, selected=False)
    selected_before = 매개변수해시(model, selected=True)
    signs_before = torch.sign(selected.detach()).cpu().numpy()
    optimizer = torch.optim.AdamW([selected], lr=g312.학습률, weight_decay=g312.감쇠)
    order = np.random.default_rng(g312.씨앗 + 20).permutation(len(events))
    frame_cache = {}
    semantic_history = []
    char_history = []
    first_gradient = 0.0
    model.train()
    for start in range(0, len(order), g312.묶음):
        local = [events[int(index)] for index in order[start:start + g312.묶음]]
        optimizer.zero_grad(set_to_none=True)
        char_loss, semantic_loss = g312.묶음손실(
            model, local, char2idx, device, frame_cache, name
        )
        if name != "글자전용" and first_gradient == 0.0:
            gradient = torch.autograd.grad(semantic_loss, selected, retain_graph=True)[0]
            first_gradient = float(gradient.detach().abs().sum().item())
        loss = char_loss + semantic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} 비유한 학습손실")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([selected], 1.0)
        optimizer.step()
        with torch.no_grad():
            selected.clamp_(-1, 1)
        char_history.append(float(char_loss.detach().cpu()))
        if name != "글자전용":
            semantic_history.append(float(semantic_loss.detach().cpu()))

    model.eval()
    signs_after = torch.sign(selected.detach()).cpu().numpy()
    tenth = max(1, len(semantic_history) // 10)
    audit = {
        "events": len(events),
        "steps": math.ceil(len(events) / g312.묶음),
        "backward_calls": math.ceil(len(events) / g312.묶음),
        "optimizer_steps": math.ceil(len(events) / g312.묶음),
        "semantic_enabled": name != "글자전용",
        "first_semantic_gradient_l1": first_gradient,
        "semantic_loss_first_10pct": (
            float(np.mean(semantic_history[:tenth])) if semantic_history else None
        ),
        "semantic_loss_last_10pct": (
            float(np.mean(semantic_history[-tenth:])) if semantic_history else None
        ),
        "char_loss_mean": float(np.mean(char_history)),
        "selected_sign_change_rate": float(np.mean(signs_before != signs_after)),
        "selected_digest_before": selected_before,
        "selected_digest_after": 매개변수해시(model, selected=True),
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": 매개변수해시(model, selected=False),
        "anchor": anchor,
    }
    return model, char2idx, idx2char, audit


def 실행():
    started = time.perf_counter()
    g312.external_contract.외부시작 = g312.외부시작
    g312.g307.외부캐시 = g312.캐시
    all_train, all_test, split = g312.g307.외부4천저메모리()
    train_words = all_train[:g312.학습문단]
    test_words = all_test[:g312.시험문단]
    original_vocabulary, _original_id, original_frequency = g312.g271.build_vocabulary(train_words)
    word_to_address = {word: g312.g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    surface = list(original_vocabulary)
    surface_by_address = dict(zip(vocabulary, surface))
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g312.g300.주소자료(train_words, word_to_address)
    test_rows = g312.g300.주소자료(test_words, word_to_address)
    graph = g312.g271.build_graph(train_rows, word_id)
    test_seen = g312.g300.직접쌍(test_rows, word_id)
    nearby = g312.g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g312.g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, g312.시험질의수, g312.씨앗 + 1
    )

    device = g312.k104.configure_device(False)
    baseline, probe, char2idx, idx2char, frame_table, baseline_anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    path_equivalence = g312.g307.원시경로동치감사(baseline, char2idx, device)
    address_roundtrip = sum(
        g312.g300.토큰복원(address) != word
        for address, word in zip(vocabulary, surface)
    )
    address_collisions = len(vocabulary) - len(set(vocabulary))
    labels, groups = g312.g306.빈도층들(vocabulary, frequency)
    label_map, label_fixed = g312.g306.빈도층뒤섞기(
        groups, len(vocabulary), g312.씨앗 + 2
    )
    events, event_audit = g312.학습사건만들기(
        train_words, word_to_address, word_id, surface, labels, groups,
        label_map, char2idx,
    )
    if len(events) < g312.학습사건수:
        raise RuntimeError(f"학습사건 부족: {len(events)} < {g312.학습사건수}")
    test_windows = g312.g310.창만들기(
        test_words, word_to_address, word_id, char2idx
    )

    baseline_bpc = g312.g310.bpc평가(baseline, test_windows, device)
    baseline_choices, semantic_targets, sentence_groups, baseline_semantic = g312.시험선택(
        baseline, queries, test_words, surface_by_address, char2idx, device
    )
    baseline_generation = g312.생성(baseline, char2idx, idx2char, device)
    del baseline
    gc.collect()
    torch.cuda.empty_cache()

    arms = {}
    for name in ("주력", "표지뒤섞기", "글자전용"):
        model, local_char2idx, local_idx2char, learning = 학습팔(name, events, device)
        choices, targets, local_groups, semantic_audit = g312.시험선택(
            model, queries, test_words, surface_by_address, local_char2idx, device
        )
        if targets != semantic_targets or local_groups != sentence_groups:
            raise AssertionError("팔 사이 유효 시험질의 정렬 불일치")
        arms[name] = {
            "learning": learning,
            "choices": choices,
            "semantic_audit": semantic_audit,
            "bpc": g312.g310.bpc평가(model, test_windows, device),
            "generation": g312.생성(model, local_char2idx, local_idx2char, device),
        }
        del model
        gc.collect()
        torch.cuda.empty_cache()

    valid_queries = []
    for query in queries:
        candidates = query[4]
        if all(g312.예측가능(surface_by_address[word], char2idx) for word in candidates):
            valid_queries.append(query)
    if [query[3] for query in valid_queries] != semantic_targets:
        raise AssertionError("CCTC와 출력경로 질의 정렬 불일치")
    cctc_choices = []
    for _digest, _pair_index, source, _target, candidates in valid_queries:
        maps = g312.g271.contribution_maps(graph, source, candidates)
        scores = g312.g271.scores_from_maps(maps, candidates)
        cctc_choices.append(g312.g271.unique_positive(scores, candidates))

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
    bootstrap = g312.g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, g312.씨앗 + 900, reps=5_000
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
        "S5_selected_sign_change_ge_0_1pct": (
            main_learning["selected_sign_change_rate"] >= 0.001
        ),
        "S6_only_selected_changed": all(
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
        "code_version": "GLIM3_313P_WORD_LINK_GLYPH_OUTPUT_ASSOCIATIVE_VALUE_TRAINING_V1",
        "verdict": (
            "GLIM3_313P_WORD_LINK_GLYPH_OUTPUT_ASSOCIATIVE_VALUE_PREFLIGHT_PASS"
            if passed else "GLIM3_313P_WORD_LINK_GLYPH_OUTPUT_ASSOCIATIVE_VALUE_PREFLIGHT_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "train_events": len(events),
            "queries": len(semantic_targets),
            "context_characters": g312.문맥글자수,
            "batch_size": g312.묶음,
            "learning_rate": g312.학습률,
            "weight_decay": g312.감쇠,
            "trained_parameters": 선택이름,
            "trained_parameter_count": 2_561 * 512,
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
            "card_sha256": g312.g310.파일해시(카드),
            "code_sha256": g312.g310.파일해시(Path(__file__)),
            "checkpoint_sha256": g312.g310.파일해시(Path(g312.k104.DEFAULT_CHECKPOINT)),
            "cache_sha256": g312.g310.파일해시(g312.캐시),
        },
        "claim_boundary": [
            "역전파·AdamW를 쓴 의미학습 표적 발판이며 최종 무역전파 학습으로 주장하지 않는다.",
            "출력연상값은 글자틀별 기존 101 값이며 낱말별 새 행이 아니다.",
            "외부 400/400 축소판이며 전체코퍼스·전역논리·packed-XNOR를 증명하지 않는다.",
        ],
    }
    g312.g307.원자저장(payload, 결과)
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
    }, ensure_ascii=False, default=g312.g306.json기본))
