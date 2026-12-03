#!/usr/bin/env python3
"""GLIM3 315P: 무손실 CCTC 선택을 기존 글몸 출력연상값에 증류한다."""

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

import GLIM3_313P_WORD_LINK_GLYPH_OUTPUT_ASSOCIATIVE_VALUE_TRAINING as g313
import GLIM3_315Q_CCTC_LOSSLESS_SELECTION_DISTILLATION_EVENT_CEILING as g315q


g312 = g313.g312
카드 = Path("GLIM3_315P_CCTC무손실선택_글몸출력증류카드.md")
결과 = Path("glim3_315p_cctc_lossless_selection_glyph_output_distillation_results.json")
사건파일 = Path("glim3_315q_cctc_teacher_events.json")
사건파일_SHA = "08476CED4D13B933CA7A371C1402261E531079ECA98F91D600E3907969C60397"
질의수 = 300
씨앗 = 315_101
생성프롬프트 = "의미는 단어와 단어 사이의 연결에서"
체크포인트출력 = Path("glim3_315p_cctc_lossless_selection_glyph_output.pt")


def 책임파괴후보(event):
    candidates = event["candidates"]
    target_index = candidates.index(event["actual"])
    digest = hashlib.sha256(
        (event["digest"] + "|315P_TEACHER_BREAK").encode("utf-8")
    ).digest()
    shift = 1 + digest[0] % (len(candidates) - 1)
    return candidates[(target_index + shift) % len(candidates)]


def 사건불러오기(train_words, char2idx):
    payload = json.loads(사건파일.read_text(encoding="utf-8"))
    if not payload.get("authorized_for_315p") or payload.get("event_count") != g315q.필요사건:
        raise AssertionError("315Q 승인사건 계약 불일치")
    by_digest = dict(train_words)
    events = []
    for source in payload["events"]:
        words = by_digest[source["digest"]]
        pair_index = int(source["pair_index"])
        if words[pair_index] != source["source"] or words[pair_index + 1] != source["target"]:
            raise AssertionError("승인사건과 원문 위치 불일치")
        candidates = list(source["candidates"])
        if len(candidates) != 8 or len(set(candidates)) != 8 or source["target"] not in candidates:
            raise AssertionError("승인사건 후보계약 불일치")
        if not all(g312.예측가능(word, char2idx) for word in candidates):
            raise AssertionError("승인 뒤 출력불가 후보 발견")
        event = {
            "digest": source["digest"],
            "pair_index": pair_index,
            "prefix": g312.문맥자르기(" ".join(words[:pair_index + 1]) + " "),
            "actual": source["target"],
            "candidates": candidates,
        }
        event["broken"] = 책임파괴후보(event)
        events.append(event)
    return events, payload


def 증류묶음손실(model, local, char2idx, device, frame_cache, arm):
    actual_texts = [event["prefix"] + event["actual"] for event in local]
    candidate_texts = [
        event["prefix"] + word
        for event in local for word in event["candidates"]
    ]
    texts = actual_texts + candidate_texts
    frames = g312.글몸묶기(texts, device, frame_cache)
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
        for event_index, event in enumerate(local):
            costs = []
            for candidate_index, word in enumerate(event["candidates"]):
                row = base + event_index * 8 + candidate_index
                costs.append(g312.낱말비용(
                    logits, row, len(event["prefix"]), word, char2idx
                ))
            positive_word = event["actual"] if arm == "주력" else event["broken"]
            positive_index = event["candidates"].index(positive_word)
            positive = costs[positive_index]
            negatives = [cost for index, cost in enumerate(costs) if index != positive_index]
            losses.extend(F.softplus(positive - negative) for negative in negatives)
        semantic_loss = torch.stack(losses).mean()
    return char_loss, semantic_loss


def 학습팔(name, events, device):
    g312.k104.seed_all(씨앗)
    model, probe, char2idx, idx2char, frame_table, anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    selected = g313.학습대상켜기(model)
    frozen_before = g313.매개변수해시(model, selected=False)
    selected_before = g313.매개변수해시(model, selected=True)
    signs_before = torch.sign(selected.detach()).cpu().numpy()
    optimizer = torch.optim.AdamW(
        [selected], lr=g312.학습률, weight_decay=g312.감쇠
    )
    order = np.random.default_rng(씨앗 + 20).permutation(len(events))
    frame_cache = {}
    semantic_history = []
    char_history = []
    first_gradient = 0.0
    model.train()
    for start in range(0, len(order), g312.묶음):
        local = [events[int(index)] for index in order[start:start + g312.묶음]]
        optimizer.zero_grad(set_to_none=True)
        char_loss, semantic_loss = 증류묶음손실(
            model, local, char2idx, device, frame_cache, name
        )
        if name != "글자전용" and first_gradient == 0.0:
            gradient = torch.autograd.grad(semantic_loss, selected, retain_graph=True)[0]
            first_gradient = float(gradient.detach().abs().sum().item())
        loss = char_loss + semantic_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{name} 비유한 증류손실")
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
        "selected_digest_after": g313.매개변수해시(model, selected=True),
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": g313.매개변수해시(model, selected=False),
        "anchor": anchor,
    }
    return model, char2idx, idx2char, audit, selected.detach().cpu().clone()


def 생성(model, char2idx, idx2char, device):
    id_to_char = {index: char for index, char in idx2char.items() if char != "<UNK>"}
    return g312.generator101.generate(
        model, 생성프롬프트, char2idx, id_to_char, device,
        max_new=80, temperature=0.85, top_k=40, seed=3151,
    )


def 실행():
    started = time.perf_counter()
    if g312.g310.파일해시(사건파일) != 사건파일_SHA:
        raise AssertionError("315Q 승인사건 SHA 불일치")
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
        test_rows, graph, test_seen, nearby, word_id, 질의수, 씨앗 + 1
    )

    device = g312.k104.configure_device(False)
    baseline, probe, char2idx, idx2char, frame_table, baseline_anchor = g312.k104.load_anchor(
        str(g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    events, event_payload = 사건불러오기(train_words, char2idx)
    path_equivalence = g312.g307.원시경로동치감사(baseline, char2idx, device)
    address_roundtrip = sum(
        g312.g300.토큰복원(address) != word
        for address, word in zip(vocabulary, original_vocabulary)
    )
    address_collisions = len(vocabulary) - len(set(vocabulary))
    test_windows = g312.g310.창만들기(
        test_words, word_to_address, word_id, char2idx
    )

    baseline_bpc = g312.g310.bpc평가(baseline, test_windows, device)
    baseline_choices, semantic_targets, sentence_groups, baseline_semantic = g312.시험선택(
        baseline, queries, test_words, surface_by_address, char2idx, device
    )
    baseline_generation = 생성(baseline, char2idx, idx2char, device)
    del baseline
    gc.collect()
    torch.cuda.empty_cache()

    arms = {}
    main_selected_state = None
    for name in ("주력", "교사책임파괴", "글자전용"):
        model, local_char2idx, local_idx2char, learning, selected_state = 학습팔(
            name, events, device
        )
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
            "generation": 생성(model, local_char2idx, local_idx2char, device),
        }
        if name == "주력":
            main_selected_state = selected_state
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
    controls = ("동결시작", "교사책임파괴", "글자전용")
    strongest = max(controls, key=lambda name: (accuracy[name], name))
    bootstrap = g312.g244.sentence_bootstrap(
        outcomes, sentence_groups, "주력", strongest, 씨앗 + 900, reps=5_000
    )
    control_choices = {
        "동결시작": baseline_choices,
        "교사책임파괴": arms["교사책임파괴"]["choices"],
        "글자전용": arms["글자전용"]["choices"],
    }
    differences = {
        name: sum(a != b for a, b in zip(arms["주력"]["choices"], values))
              / max(1, len(semantic_targets))
        for name, values in control_choices.items()
    }
    main_learning = arms["주력"]["learning"]
    mechanism_gates = {
        "S1_contract_integrity": (
            event_payload["authorized_for_315p"]
            and len(events) == g315q.필요사건
            and split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_roundtrip == 0
            and address_collisions == 0
            and all(path_equivalence.values())
        ),
        "S2_direct_unseen_queries_ge_200": len(semantic_targets) >= 200,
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
    if passed:
        model, probe, save_char2idx, save_idx2char, frame_table, anchor = g312.k104.load_anchor(
            str(g312.k104.DEFAULT_CHECKPOINT), device
        )
        del probe, frame_table
        selected = g313.학습대상켜기(model)
        with torch.no_grad():
            selected.copy_(main_selected_state.to(device))
        torch.save({
            "model_state_dict": model.state_dict(),
            "char2idx": save_char2idx,
            "idx2char": save_idx2char,
            "metadata": {
                "code_version": "GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION_V1",
                "base_anchor": anchor,
                "event_file_sha256": 사건파일_SHA,
            },
        }, 체크포인트출력)
        del model

    payload = {
        "code_version": "GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION_V1",
        "verdict": (
            "GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION_PREFLIGHT_PASS"
            if passed else "GLIM3_315P_CCTC_LOSSLESS_SELECTION_GLYPH_OUTPUT_DISTILLATION_PREFLIGHT_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "train_events": len(events),
            "queries": len(semantic_targets),
            "context_characters": g312.문맥글자수,
            "candidates_per_event": 8,
            "batch_size": g312.묶음,
            "learning_rate": g312.학습률,
            "weight_decay": g312.감쇠,
            "trained_parameters": g313.선택이름,
            "trained_parameter_count": 2_561 * 512,
            "backprop_used": True,
            "packed_xnor_executed": 0,
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "path_equivalence": path_equivalence,
            "address_roundtrip_errors": address_roundtrip,
            "address_collisions": address_collisions,
            "baseline_anchor": baseline_anchor,
            "baseline_semantic": baseline_semantic,
            "event_file_sha256": 사건파일_SHA,
            "checkpoint_written": str(체크포인트출력) if passed else None,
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
            "역전파·AdamW와 CCTC 자기교사를 쓴 증류발판이며 최종 무역전파 학습으로 주장하지 않는다.",
            "외부 3,213/787 축소캐시이며 전체코퍼스·전역논리·packed-XNOR를 증명하지 않는다.",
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
