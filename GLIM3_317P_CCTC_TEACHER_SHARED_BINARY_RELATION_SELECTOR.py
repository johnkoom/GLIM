#!/usr/bin/env python3
"""GLIM3 317P: 깨끗한 CCTC 교사를 공유 이진 관계선택기에 학습한다."""

from __future__ import annotations

import collections
import copy
import gc
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_105W_SHARED_BINARY_EXACT_COMPATIBILITY_LOCAL as g105w
import GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION as g315p


g312 = g315p.g312
카드 = Path("GLIM3_317P_CCTC교사_공유이진관계선택기카드.md")
결과 = Path("glim3_317p_cctc_teacher_shared_binary_relation_selector_results.json")
선택기출력 = Path("glim3_317p_shared_binary_relation_selector.pt")
씨앗들 = (317_101, 317_102, 317_103)
바퀴 = 5
묶음 = 128
학습률 = 1e-3
생성걸음 = 12
코드버전 = "GLIM3_317P_CCTC_TEACHER_SHARED_BINARY_RELATION_SELECTOR_V1"


def 문맥인코드(model, prefixes, char2idx, device):
    output = torch.empty((len(prefixes), 512), dtype=torch.int8)
    groups = collections.defaultdict(list)
    for index, prefix in enumerate(prefixes):
        groups[len(prefix)].append(index)
    frame_cache = {}
    model.eval()
    with torch.inference_mode():
        for length, indices in groups.items():
            for start in range(0, len(indices), 32):
                local = indices[start:start + 32]
                if length == 0:
                    raise RuntimeError("빈 문맥")
                frames = g312.글몸묶기(
                    [prefixes[index] for index in local], device, frame_cache
                )
                with g105w.gen101.autocast_context(device):
                    _logits, states = model.forward_frames(frames, return_states=True)
                q3 = torch.clamp(
                    torch.round(states[:, -1].float().cpu() * 8), -32, 31
                ).to(torch.int8)
                output[torch.as_tensor(local, dtype=torch.long)] = q3
    return output, {
        "rows": len(prefixes),
        "arbitrary_glim_frames": True,
        "fixed_q3": True,
    }


def 낱말특징표(train_events, test_events, char2idx, frame_table):
    words = sorted({
        word for event in train_events + test_events for word in event["candidates"]
    })
    local = {word: index for index, word in enumerate(words)}
    features = np.stack([
        g105w.word_frame_feature(word, char2idx, frame_table) for word in words
    ])
    packed = {}
    collisions = 0
    for word, feature in zip(words, features):
        prior = packed.setdefault(feature.tobytes(), word)
        collisions += int(prior != word)
    def indices(events):
        return np.asarray([
            [local[word] for word in event["candidates"]] for event in events
        ], dtype=np.int64)
    return torch.from_numpy(features), indices(train_events), indices(test_events), {
        "compiled_words": len(words),
        "feature_dimensions": g105w.WORD_FEATURES,
        "feature_collisions": collisions,
        "learned_per_word_rows": 0,
    }


def 학습(model, contexts, candidate_local, labels, features, seed):
    model = copy.deepcopy(model).to(contexts.device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=학습률, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    history = []
    first_gradient = None
    model.train()
    for epoch in range(바퀴):
        order = rng.permutation(len(labels))
        loss_sum = 0.0
        correct = 0
        for start in range(0, len(order), 묶음):
            index = torch.as_tensor(order[start:start + 묶음], device=contexts.device)
            context = contexts[index].float() / 8.0
            candidates = features[candidate_local[index]].float()
            target = labels[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(context, candidates)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            if first_gradient is None:
                first_gradient = g105w.gradient_norm(model)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(index)
            correct += int((logits.argmax(-1) == target).sum().cpu())
        history.append({
            "epoch": epoch + 1,
            "loss": loss_sum / len(labels),
            "accuracy": correct / len(labels),
        })
    return model.eval(), {"history": history, "first_gradient": first_gradient}


@torch.inference_mode()
def 예측(model, contexts, candidate_local, features):
    output = []
    for start in range(0, len(contexts), 256):
        context = contexts[start:start + 256].float() / 8.0
        local = candidate_local[start:start + 256]
        candidates = features[local].float()
        output.append(model(context, candidates).argmax(-1).cpu().numpy())
    return np.concatenate(output)


def 붓스트랩(main_hits, control_hits, groups, seed, repeats=5000):
    buckets = collections.defaultdict(list)
    for index, group in enumerate(groups):
        buckets[group].append(index)
    keys = list(buckets)
    rng = np.random.default_rng(seed)
    gaps = np.empty(repeats, dtype=np.float64)
    for repeat in range(repeats):
        chosen = rng.integers(0, len(keys), len(keys))
        indices = [index for position in chosen for index in buckets[keys[position]]]
        gaps[repeat] = 100.0 * (
            main_hits[:, indices].mean() - control_hits[:, indices].mean()
        )
    return {"groups": len(keys), "ci95": [float(np.quantile(gaps, .025)),
                                              float(np.quantile(gaps, .975))]}


def 전체후보(graph, source, surface_by_address, limit=8):
    dots = graph["shared_dots"](source)
    scores = collections.Counter()
    for donor, similarity in dots.items():
        for candidate, value in graph["profiles"].get(donor, {}).items():
            if candidate != source and len(surface_by_address.get(candidate, "")) <= 16:
                scores[candidate] += similarity * value
    return [candidate for candidate, score in scores.most_common(limit) if score > 0]


@torch.inference_mode()
def 관계생성(selector, prompt, model, graph, word_to_address, surface_by_address,
             char2idx, frame_table, device):
    text = prompt
    emitted = []
    feature_cache = {}
    for _ in range(생성걸음):
        source_word = text.rstrip().split()[-1]
        source = word_to_address.get(source_word)
        if source is None:
            break
        candidates = 전체후보(graph, source, surface_by_address)
        words = [surface_by_address[candidate] for candidate in candidates]
        words = [word for word in words if word and all(char in char2idx for char in word)]
        if len(words) < 2:
            break
        prefix = g312.문맥자르기(text + ("" if text.endswith(" ") else " "))
        context, _ = 문맥인코드(model, [prefix], char2idx, device)
        local_features = []
        for word in words:
            if word not in feature_cache:
                feature_cache[word] = g105w.word_frame_feature(word, char2idx, frame_table)
            local_features.append(feature_cache[word])
        candidate = torch.as_tensor(np.stack(local_features), device=device).unsqueeze(0)
        logits = selector(context.to(device).float() / 8.0, candidate.float())
        word = words[int(logits.argmax(-1).item())]
        emitted.append(word)
        text += ("" if text.endswith(" ") else " ") + word
    continuation = " ".join(emitted)
    grams = [tuple(emitted[i:i+4]) for i in range(max(0, len(emitted)-3))]
    repeat4 = 0.0 if not grams else 1.0 - len(set(grams)) / len(grams)
    return {"continuation": continuation, "words": len(emitted), "repeat4_word": repeat4}


def 실행(smoke=False):
    started = time.perf_counter()
    g312.external_contract.외부시작 = g312.외부시작
    g312.g307.외부캐시 = g312.캐시
    train_words, test_words, split = g312.g307.외부4천저메모리()
    original_vocabulary, _original_id, original_frequency = g312.g271.build_vocabulary(train_words)
    word_to_address = {word: g312.g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    surface_by_address = dict(zip(vocabulary, original_vocabulary))
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original_vocabulary
    })
    train_rows = g312.g300.주소자료(train_words, word_to_address)
    test_rows = g312.g300.주소자료(test_words, word_to_address)
    graph = g312.g271.build_graph(train_rows, word_id)
    test_seen = g312.g300.직접쌍(test_rows, word_id)
    nearby = g312.g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g312.g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, 300, g315p.씨앗 + 1
    )

    device = g312.k104.configure_device(False)
    base, probe, char2idx, idx2char, frame_table, anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    base.eval()
    train_events, event_payload = g315p.사건불러오기(train_words, char2idx)
    train_events = [event for event in train_events if all(
        1 <= len(word) <= 16 for word in event["candidates"]
    )]
    if smoke:
        train_events = train_events[:8]

    by_digest = dict(test_words)
    test_events = []
    selected_queries = []
    for query in queries:
        digest, pair_index, source, target, candidates = query
        words = [surface_by_address[candidate] for candidate in candidates]
        if not all(1 <= len(word) <= 16 and g312.예측가능(word, char2idx) for word in words):
            continue
        source_words = by_digest[digest]
        prefix = g312.문맥자르기(" ".join(source_words[:pair_index + 1]) + " ")
        test_events.append({
            "digest": digest,
            "prefix": prefix,
            "actual": surface_by_address[target],
            "candidates": words,
        })
        selected_queries.append(query)
        if smoke and len(test_events) >= 16:
            break

    if not smoke and len(test_events) < 200:
        raise AssertionError("유효 직접미본 시험 200 미만")
    frame_np = base.frame_table.detach().float().cpu().numpy()
    features_cpu, train_local_np, test_local_np, feature_audit = 낱말특징표(
        train_events, test_events, char2idx, frame_np
    )
    train_context_cpu, train_context_audit = 문맥인코드(
        base, [event["prefix"] for event in train_events], char2idx, device
    )
    test_context_cpu, test_context_audit = 문맥인코드(
        base, [event["prefix"] for event in test_events], char2idx, device
    )
    features = features_cpu.to(device)
    train_context = train_context_cpu.to(device)
    test_context = test_context_cpu.to(device)
    train_local = torch.as_tensor(train_local_np, device=device)
    test_local = torch.as_tensor(test_local_np, device=device)
    labels_np = np.asarray([
        event["candidates"].index(event["actual"]) for event in train_events
    ])
    broken_np = np.asarray([
        event["candidates"].index(event["broken"]) for event in train_events
    ])
    test_labels_np = np.asarray([
        event["candidates"].index(event["actual"]) for event in test_events
    ])
    labels = torch.as_tensor(labels_np, device=device)
    broken = torch.as_tensor(broken_np, device=device)
    permutation = np.roll(np.arange(len(train_events)), 1)
    shuffled_context = train_context[torch.as_tensor(permutation, device=device)]

    if smoke:
        seed = 씨앗들[0]
        torch.manual_seed(seed)
        main, learning = 학습(
            g105w.BinaryDual(), train_context, train_local, labels, features, seed
        )
        prediction = 예측(main, test_context, test_local, features)
        return {
            "smoke": True,
            "train_events": len(train_events),
            "test_events": len(test_events),
            "first_gradient": learning["first_gradient"],
            "loss_decreased": learning["history"][-1]["loss"] < learning["history"][0]["loss"],
            "predictions": len(prediction),
            "feature_collisions": feature_audit["feature_collisions"],
        }

    seed_rows = []
    predictions = collections.defaultdict(list)
    main_models = []
    for seed in 씨앗들:
        torch.manual_seed(seed)
        initial_float = g105w.FloatDual()
        initial_binary = g105w.BinaryDual()
        arms = {
            "float": (initial_float, train_context, labels),
            "binary": (initial_binary, train_context, labels),
            "문맥책임파괴": (copy.deepcopy(initial_binary), shuffled_context, labels),
            "표지책임파괴": (copy.deepcopy(initial_binary), train_context, broken),
        }
        row = {"seed": seed, "arms": {}}
        for name, (initial, contexts, targets) in arms.items():
            trained, learning = 학습(
                initial, contexts, train_local, targets, features, seed
            )
            prediction = 예측(trained, test_context, test_local, features)
            predictions[name].append(prediction)
            row["arms"][name] = {
                "accuracy_percent": 100.0 * float(np.mean(prediction == test_labels_np)),
                "learning": learning,
            }
            if name == "binary":
                main_models.append(copy.deepcopy(trained).cpu())
            del trained
            gc.collect()
            torch.cuda.empty_cache()
        seed_rows.append(row)

    prediction_arrays = {name: np.stack(rows) for name, rows in predictions.items()}
    accuracy = {
        name: 100.0 * float(np.mean(rows == test_labels_np[None, :]))
        for name, rows in prediction_arrays.items()
    }
    baseline_choices, targets, sentence_groups, baseline_audit = g312.시험선택(
        base, selected_queries, test_words, surface_by_address, char2idx, device
    )
    if len(targets) != len(test_events):
        raise AssertionError("동결 101과 선택기 시험 정렬 불일치")
    baseline_words = np.asarray([
        event["candidates"].index(surface_by_address[choice])
        for event, choice in zip(test_events, baseline_choices)
    ])
    baseline_accuracy = 100.0 * float(np.mean(baseline_words == test_labels_np))
    cctc_words = []
    for query, event in zip(selected_queries, test_events):
        _digest, _pair, source, _target, candidates = query
        maps = g312.g271.contribution_maps(graph, source, candidates)
        scores = g312.g271.scores_from_maps(maps, candidates)
        choice = g312.g271.unique_positive(scores, candidates)
        cctc_words.append(-1 if choice is None else event["candidates"].index(surface_by_address[choice]))
    cctc_accuracy = 100.0 * float(np.mean(np.asarray(cctc_words) == test_labels_np))
    control_accuracies = {
        "동결101": baseline_accuracy,
        "문맥책임파괴": accuracy["문맥책임파괴"],
        "표지책임파괴": accuracy["표지책임파괴"],
    }
    strongest = max(control_accuracies, key=control_accuracies.get)
    control_hits = (
        np.broadcast_to((baseline_words == test_labels_np)[None, :], (3, len(test_events)))
        if strongest == "동결101" else
        prediction_arrays[strongest] == test_labels_np[None, :]
    )
    main_hits = prediction_arrays["binary"] == test_labels_np[None, :]
    bootstrap = 붓스트랩(
        main_hits, control_hits, [event["digest"] for event in test_events], 씨앗들[0]
    )
    differences = {
        name: float(np.mean(prediction_arrays["binary"] != prediction_arrays[name]))
        for name in ("문맥책임파괴", "표지책임파괴")
    }
    losses_decrease = all(
        row["arms"]["binary"]["learning"]["history"][-1]["loss"]
        < row["arms"]["binary"]["learning"]["history"][0]["loss"]
        for row in seed_rows
    )
    gradients = all(
        row["arms"]["binary"]["learning"]["first_gradient"] > 0 for row in seed_rows
    )
    each_seed_control = all(
        row["arms"]["binary"]["accuracy_percent"]
        > max(row["arms"]["문맥책임파괴"]["accuracy_percent"],
              row["arms"]["표지책임파괴"]["accuracy_percent"])
        for row in seed_rows
    )
    gates = {
        "G1_contract": split["exact_train_test_overlap"] == 0
        and query_audit["graph_pair_leaks"] == 0
        and feature_audit["feature_collisions"] == 0,
        "G2_queries_ge_200": len(test_events) >= 200,
        "G3_gradient_and_loss": gradients and losses_decrease,
        "G4_each_seed_beats_training_controls": each_seed_control,
        "G5_choice_diff_controls_ge_20pct": all(value >= .20 for value in differences.values()),
        "G6_gain_strongest_ge_5pp": accuracy["binary"] - control_accuracies[strongest] >= 5.0,
        "G7_bootstrap_low_gt_zero": bootstrap["ci95"][0] > 0,
        "G8_gain_frozen_ge_5pp": accuracy["binary"] - baseline_accuracy >= 5.0,
        "G9_within_cctc_5pp": accuracy["binary"] >= cctc_accuracy - 5.0,
    }
    passed = all(gates.values())
    generation = None
    if passed:
        generator_model = main_models[0].to(device).eval()
        prompts = [
            "의미는 단어와 단어 사이의 연결에서",
            "인공지능이 긴 문맥을 기억하려면",
            "옛날 어느 작은 마을에",
        ]
        generation = {
            "동결101": {prompt: g315p.생성(base, char2idx, idx2char, device)
                       for prompt in prompts[:1]},
            "공유이진선택기": {
                prompt: 관계생성(generator_model, prompt, base, graph, word_to_address,
                                 surface_by_address, char2idx, frame_np, device)
                for prompt in prompts
            },
        }
        torch.save({
            "selector_state_dict": main_models[0].state_dict(),
            "metadata": {"code_version": 코드버전, "hidden_bits": g105w.HIDDEN_BITS,
                         "event_file_sha256": g315p.사건파일_SHA},
        }, 선택기출력)

    payload = {
        "code_version": 코드버전,
        "verdict": "GLIM3_317P_SHARED_BINARY_RELATION_SELECTOR_PASS" if passed else
                   "GLIM3_317P_SHARED_BINARY_RELATION_SELECTOR_FAIL",
        "configuration": {"train_events": len(train_events), "test_events": len(test_events),
                          "hidden_bits": g105w.HIDDEN_BITS, "epochs": 바퀴,
                          "batch": 묶음, "learning_rate": 학습률,
                          "learned_per_word_rows": 0, "backprop_used": True,
                          "packed_xnor_executed": 0},
        "accuracy_percent": {**accuracy, "동결101": baseline_accuracy, "CCTC": cctc_accuracy},
        "strongest_control": strongest,
        "control_accuracies": control_accuracies,
        "choice_difference_rates": differences,
        "bootstrap": bootstrap,
        "gates": gates,
        "seeds": seed_rows,
        "generation": generation,
        "audit": {"split": split, "query": query_audit, "event_authorized":
                  event_payload["authorized_for_315p"], "feature": feature_audit,
                  "train_context": train_context_audit, "test_context": test_context_audit,
                  "baseline": baseline_audit, "anchor": anchor,
                  "checkpoint_written": str(선택기출력) if passed else None},
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {"card_sha256": g312.g310.파일해시(카드),
                       "code_sha256": g312.g310.파일해시(Path(__file__)),
                       "base_checkpoint_sha256": g312.g310.파일해시(Path(g312.k104.DEFAULT_CHECKPOINT)),
                       "event_file_sha256": g315p.사건파일_SHA},
        "claim_boundary": [
            "STE·AdamW 발판이며 최종 무역전파 학습 주장이 아니다.",
            "공유 선택기만 이진이며 101 순환몸통 전체 packed-XNOR 주장이 아니다.",
        ],
    }
    g312.g307.원자저장(payload, 결과)
    return payload


if __name__ == "__main__":
    result = 실행(False)
    print(json.dumps({
        "verdict": result["verdict"], "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"], "bootstrap": result["bootstrap"],
        "choice_difference_rates": result["choice_difference_rates"],
        "gates": result["gates"], "generation": result["generation"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g312.g306.json기본))
