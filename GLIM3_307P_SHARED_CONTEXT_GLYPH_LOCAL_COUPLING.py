#!/usr/bin/env python3
"""GLIM3 307P: 동결 101 문맥상태와 개방어휘 글몸열을 공용 정수행렬로 국소결합한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import ijson
import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_121A_114D_FROZEN_101_FINITE_CASHIN_LOCAL as a121
import GLIM3_244A_CLAUDE06_FAIR_CONTROL_AUDIT as g244
import GLIM3_271P_DONOR_RELIABILITY_LOCAL_LEARNING as g271
import GLIM3_300P_ANONYMOUS_PATH_MOTIF_RESIDUAL_LANE as g300
import GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION as g306a
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306


코드판 = "GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING_V1"
카드 = Path("GLIM3_307P_공유문맥글몸_국소결합학습카드.md")
결과 = Path("glim3_307p_shared_context_glyph_local_coupling_results.json")
씨앗 = 307_001
문맥뒤섞기씨앗 = 307_501
표지뒤섞기씨앗 = 307_502
숨은폭 = 64
포화 = 7
학습묶음 = 256
시험질의수 = 300
후보수 = 8
회전보폭 = 37
외부캐시 = Path("glim3_307p_external4k_exact_cache.json")


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 원자저장(payload: dict, path: Path):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=g306.json기본) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def 외부4천저메모리():
    """2.8M prior SHA를 RAM에 쌓지 않고 두 번 훑어 정확중복만 제거한다."""
    started = time.perf_counter()
    if 외부캐시.exists():
        cached = json.loads(외부캐시.read_text(encoding="utf-8"))
        if (
            cached.get("code_version") != "GLIM3_307P_EXTERNAL4K_EXACT_CACHE_V1"
            or int(cached.get("offset", -1)) != g306a.외부시작
            or int(cached.get("unique", -1)) != g306a.외부고유문단
            or cached.get("archive_sha256") != 파일해시(Path(g306a.b253.ARCHIVE))
            or int(cached.get("exact_prior_overlap", -1)) != 0
            or int(cached.get("exact_j25_306p_overlap", -1)) != 0
        ):
            raise RuntimeError("307P 외부캐시 계약 또는 원본해시 불일치")
        rows = [(str(digest), list(words)) for digest, words in cached["rows"]]
        train = [row for row in rows if int(row[0][:16], 16) % 5 != 0]
        test = [row for row in rows if int(row[0][:16], 16) % 5 == 0]
        return train, test, {
            "source": str(Path(g306a.b253.ARCHIVE).resolve()),
            "archive_sha256": cached["archive_sha256"],
            "offset": cached["offset"],
            "requested_unique": cached["unique"],
            "unique": len(rows),
            "candidate_rows_before_prior_filter": cached["candidate_rows_before_prior_filter"],
            "duplicates_removed": cached["duplicates_removed"],
            "excluded_prior_exact": cached["excluded_prior_exact"],
            "train": len(train),
            "test": len(test),
            "exact_train_test_overlap": 0,
            "exact_prior_overlap": cached["exact_prior_overlap"],
            "exact_j25_306p_overlap": cached["exact_j25_306p_overlap"],
            "reader": "verified exact cache",
            "cache_sha256": 파일해시(외부캐시),
            "cache_build_elapsed_seconds": cached["elapsed_seconds"],
            "read_elapsed_seconds": time.perf_counter() - started,
        }
    candidate_rows = []
    post_seen = set()
    cursor = 0
    post_duplicates = 0
    first_pass_documents = 0
    with zipfile.ZipFile(g306a.b253.ARCHIVE) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
            key=lambda entry: entry.filename,
        )
        stop = False
        for entry in entries:
            with archive.open(entry) as raw:
                for document in ijson.items(raw, "document.item"):
                    first_pass_documents += 1
                    for paragraph in document.get("paragraph", []):
                        normalized = " ".join(str(paragraph.get("form", "")).split())
                        words = normalized.split()
                        if len(normalized) < 10 or len(words) < 2:
                            continue
                        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                        if cursor < g306a.외부시작:
                            cursor += 1
                            continue
                        if len(candidate_rows) >= 5_000:
                            stop = True
                            break
                        if digest in post_seen:
                            post_duplicates += 1
                            continue
                        post_seen.add(digest)
                        candidate_rows.append((digest, words))
                    if stop:
                        break
            if stop:
                break

    candidate_set = {digest for digest, _words in candidate_rows}
    prior_matches = set()
    cursor = 0
    second_pass_documents = 0
    with zipfile.ZipFile(g306a.b253.ARCHIVE) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
            key=lambda entry: entry.filename,
        )
        stop = False
        for entry in entries:
            with archive.open(entry) as raw:
                for document in ijson.items(raw, "document.item"):
                    second_pass_documents += 1
                    for paragraph in document.get("paragraph", []):
                        normalized = " ".join(str(paragraph.get("form", "")).split())
                        words = normalized.split()
                        if len(normalized) < 10 or len(words) < 2:
                            continue
                        if cursor >= g306a.외부시작:
                            stop = True
                            break
                        digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                        if digest in candidate_set:
                            prior_matches.add(digest)
                        cursor += 1
                    if stop:
                        break
            if stop:
                break

    rows = [
        (digest.hex(), words)
        for digest, words in candidate_rows
        if digest not in prior_matches
    ][: g306a.외부고유문단]
    if len(rows) != g306a.외부고유문단:
        raise RuntimeError(f"외부 고유문단 부족: {len(rows):,}")
    j25 = g306a.J25기준해시()
    j25_overlap = len({digest for digest, _words in rows} & j25)
    train = [row for row in rows if int(row[0][:16], 16) % 5 != 0]
    test = [row for row in rows if int(row[0][:16], 16) % 5 == 0]
    return train, test, {
        "source": str(Path(g306a.b253.ARCHIVE).resolve()),
        "archive_sha256": 파일해시(Path(g306a.b253.ARCHIVE)),
        "offset": g306a.외부시작,
        "requested_unique": g306a.외부고유문단,
        "unique": len(rows),
        "candidate_rows_before_prior_filter": len(candidate_rows),
        "duplicates_removed": post_duplicates,
        "excluded_prior_exact": len(prior_matches),
        "documents_scanned_two_passes": first_pass_documents + second_pass_documents,
        "train": len(train),
        "test": len(test),
        "exact_train_test_overlap": 0,
        "exact_prior_overlap": 0,
        "exact_j25_306p_overlap": j25_overlap,
        "reader": "two-pass exact low-memory",
        "read_elapsed_seconds": time.perf_counter() - started,
    }


def 원시틀(char: str) -> np.ndarray:
    return np.asarray(k104.g101.build_glim_frame(char), dtype=np.float32)


def 원시경로동치감사(model, char2idx, device):
    known = [char for char, index in sorted(char2idx.items(), key=lambda item: item[1]) if index > 0]
    known = known[: min(256, len(known))]
    ids = torch.tensor([[char2idx[char] for char in known]], dtype=torch.long, device=device)
    frames = torch.tensor(
        np.stack([원시틀(char) for char in known])[None, ...],
        dtype=torch.float32,
        device=device,
    )
    with torch.inference_mode(), k104.autocast_ctx():
        token_logits, token_states = model(ids, return_states=True)
        frame_logits, frame_states = model.forward_frames(frames, return_states=True)
    frame_table_equal = bool(torch.equal(model.frame_table[ids], frames))
    state_equal = bool(torch.equal(token_states, frame_states))
    logit_equal = bool(torch.equal(token_logits, frame_logits))
    return {
        "known_characters": len(known),
        "frame_table_equal": frame_table_equal,
        "state_bit_exact": state_equal,
        "logit_bit_exact": logit_equal,
    }


def 원시상태추출(
    rows,
    word_to_address,
    word_id,
    model,
    device,
    batch_size,
    wanted=None,
):
    frame_cache = {}
    prepared = []
    zero_nonspace = 0
    total_characters = 0
    for digest, words in rows:
        text, positions, targets, _pair_indices = g306.문장본문과사건(
            words, word_to_address, word_id
        )
        if wanted is not None:
            selected = wanted.get(digest, ())
            if not selected:
                continue
            position_to_target = dict(zip(positions, targets))
            positions = [position for position in selected if position in position_to_target]
            targets = [position_to_target[position] for position in positions]
        if not text or not positions:
            continue
        frames = []
        for char in text:
            if char not in frame_cache:
                frame_cache[char] = 원시틀(char)
            frame = frame_cache[char]
            zero_nonspace += int(char != " " and not np.any(frame))
            total_characters += 1
            frames.append(frame)
        prepared.append((len(text), digest, np.stack(frames), positions, targets))

    prepared.sort(key=lambda row: row[0])
    event_states = []
    event_targets = []
    event_keys = []
    for start in range(0, len(prepared), batch_size):
        local = prepared[start : start + batch_size]
        maximum = max(row[0] for row in local)
        batch = torch.zeros(
            (len(local), maximum, k104.g101.TOTAL_BITS),
            dtype=torch.float32,
            device=device,
        )
        for row_index, (_length, _digest, frames, _positions, _targets) in enumerate(local):
            batch[row_index, : len(frames)] = torch.from_numpy(frames).to(device)
        with torch.inference_mode(), k104.autocast_ctx():
            _logits, states = model.forward_frames(batch, return_states=True)
        batch_indices = []
        time_indices = []
        local_targets = []
        local_keys = []
        for row_index, (_length, digest, _frames, positions, targets) in enumerate(local):
            batch_indices.extend([row_index] * len(positions))
            time_indices.extend(positions)
            local_targets.extend(targets)
            local_keys.extend((digest, position) for position in positions)
        selected = states[
            torch.tensor(batch_indices, dtype=torch.long, device=device),
            torch.tensor(time_indices, dtype=torch.long, device=device),
        ]
        signs = torch.where(selected >= 0, 1, -1).to(torch.int8).cpu().numpy()
        event_states.append(signs)
        event_targets.extend(local_targets)
        event_keys.extend(local_keys)
        del batch, states, selected, signs
    width = int(k104.g101.BINARY_DIM)
    return (
        np.concatenate(event_states) if event_states else np.empty((0, width), np.int8),
        np.asarray(event_targets, dtype=np.int32),
        event_keys,
        {
            "rows_executed": len(prepared),
            "events": len(event_targets),
            "characters": total_characters,
            "zero_nonspace_frames": zero_nonspace,
            "raw_frame_coverage": 1.0 - zero_nonspace / max(1, total_characters),
        },
    )


def 글몸열코드(model, words, device):
    characters = sorted({char for word in words for char in word} | {" "})
    frames = torch.tensor(
        np.stack([원시틀(char) for char in characters]),
        dtype=torch.float32,
        device=device,
    )
    with torch.inference_mode(), k104.autocast_ctx():
        identities = model.encode_frames(frames)
    signs = torch.where(identities >= 0, 1, -1).to(torch.int8).cpu().numpy()
    char_code = dict(zip(characters, signs))
    width = signs.shape[1]
    codes = np.empty((len(words), width), dtype=np.int8)
    for word_index, word in enumerate(words):
        state = np.ones(width, dtype=np.int8)
        for position, char in enumerate(word):
            state = np.roll(state, 1)
            state *= np.roll(char_code[char], ((position + 1) * 회전보폭) % width)
        state = np.roll(state, 1)
        state *= np.roll(char_code[" "], ((len(word) + 1) * 회전보폭) % width)
        codes[word_index] = state
    packed = [np.packbits(code > 0).tobytes() for code in codes]
    return codes, {
        "words": len(words),
        "characters": len(characters),
        "distinct_codes": len(set(packed)),
        "collisions": len(words) - len(set(packed)),
        "coverage": 1.0,
    }


def walsh배선(rows: int, columns: int, phase: int):
    r = np.arange(rows, dtype=np.int64)[:, None]
    c = (np.arange(columns, dtype=np.int64)[None, :] * 73 + phase * 19) % columns
    values = np.bitwise_and(r + phase * rows, c)
    parity = np.zeros_like(values)
    for bit in range(max(1, columns.bit_length())):
        parity ^= (values >> bit) & 1
    return np.where(parity == 0, 1, -1).astype(np.int8)


def 음성표(targets, groups, seed):
    rng = np.random.default_rng(seed)
    group_by_word = np.empty(max(max(rows) for rows in groups.values()) + 1, dtype=np.int16)
    for label, rows in groups.items():
        group_by_word[rows] = label
    negatives = np.full(len(targets), -1, dtype=np.int32)
    for label, rows in groups.items():
        positions = np.flatnonzero(group_by_word[targets] == label)
        if not len(positions) or len(rows) < 2:
            continue
        chosen = rows[rng.integers(0, len(rows), size=len(positions))]
        same = chosen == targets[positions]
        while np.any(same):
            chosen[same] = rows[rng.integers(0, len(rows), size=int(same.sum()))]
            same = chosen == targets[positions]
        negatives[positions] = chosen
    return negatives


def 완전뒤섞기(length: int, seed: int) -> np.ndarray:
    """원래 자리 보존이 0인 결정론적 전역 순열을 만든다."""
    if length < 2:
        raise ValueError("완전뒤섞기에는 사건이 두 개 이상 필요하다")
    rng = np.random.default_rng(seed)
    order = rng.permutation(length).astype(np.int32, copy=False)
    fixed = np.flatnonzero(order == np.arange(length))
    if len(fixed) == 1:
        left = int(fixed[0])
        right = (left + 1) % length
        order[left], order[right] = order[right], order[left]
    elif len(fixed) > 1:
        order[fixed] = np.roll(order[fixed], 1)
    if np.any(order == np.arange(length)):
        raise AssertionError("문맥 완전뒤섞기 고정점 제거 실패")
    return order


def 국소학습(states, targets, codes, groups, device, seed, state_order=None, label_map=None):
    if state_order is not None:
        states = states[state_order]
    if label_map is not None:
        targets = label_map[targets]
    negatives = 음성표(targets, groups, seed)
    valid = negatives >= 0
    states = states[valid]
    targets = targets[valid]
    negatives = negatives[valid]

    initial_a = walsh배선(숨은폭, states.shape[1], 1)
    initial_b = walsh배선(숨은폭, codes.shape[1], 2)
    a = torch.from_numpy(initial_a).to(device=device, dtype=torch.float32)
    b = torch.from_numpy(initial_b).to(device=device, dtype=torch.float32)
    code_tensor = torch.from_numpy(codes).to(device=device, dtype=torch.float32)
    updates = mistake_examples = active_batches = 0
    margins_before = []
    for start in range(0, len(states), 학습묶음):
        stop = min(len(states), start + 학습묶음)
        s = torch.from_numpy(states[start:stop]).to(device=device, dtype=torch.float32)
        wp = code_tensor[torch.from_numpy(targets[start:stop]).to(device)]
        wn = code_tensor[torch.from_numpy(negatives[start:stop]).to(device)]
        q = torch.where(s @ a.T >= 0, 1.0, -1.0)
        p = torch.where(wp @ b.T >= 0, 1.0, -1.0)
        n = torch.where(wn @ b.T >= 0, 1.0, -1.0)
        margin = (q * (p - n)).sum(dim=1)
        mask = margin <= 0
        margins_before.extend(margin.detach().cpu().tolist())
        count = int(mask.sum().item())
        mistake_examples += count
        if not count:
            continue
        active_batches += 1
        s = s[mask]
        wp = wp[mask]
        wn = wn[mask]
        q = q[mask]
        p = p[mask]
        n = n[mask]
        delta_a = torch.sign((p - n).T @ s)
        delta_b = torch.sign(q.T @ (wp - wn))
        a = torch.clamp(a + delta_a, -포화, 포화)
        b = torch.clamp(b + delta_b, -포화, 포화)
        updates += 1

    integer_grid = bool(torch.equal(a, torch.round(a)) and torch.equal(b, torch.round(b)))
    bounded = bool(a.abs().max().item() <= 포화 and b.abs().max().item() <= 포화)
    a8 = a.to(torch.int8).cpu().numpy()
    b8 = b.to(torch.int8).cpu().numpy()
    sign_change = (
        np.count_nonzero(np.sign(a8) != np.sign(initial_a))
        + np.count_nonzero(np.sign(b8) != np.sign(initial_b))
    ) / (a8.size + b8.size)
    return a8, b8, {
        "observations": int(len(states)),
        "mistake_examples": mistake_examples,
        "mistake_rate": mistake_examples / max(1, len(states)),
        "active_batches": active_batches,
        "weight_updates": updates,
        "weight_sign_change_rate": float(sign_change),
        "integer_grid": integer_grid,
        "bounded_pm7": bounded,
        "mean_initial_margin": float(np.mean(margins_before)) if margins_before else 0.0,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "tensor_carrier": "float32 exact integer-valued simulation; not packed-XNOR",
    }


def 고정배선(width):
    return walsh배선(숨은폭, width, 1), walsh배선(숨은폭, width, 2)


def 결합선택(a, b, state, candidates, word_id, codes):
    q = np.where(a.astype(np.int32) @ state.astype(np.int32) >= 0, 1, -1)
    candidate_ids = np.asarray([word_id[word] for word in candidates], dtype=np.int32)
    projected = codes[candidate_ids].astype(np.int32) @ b.astype(np.int32).T
    projected = np.where(projected >= 0, 1, -1)
    scores = projected @ q
    maximum = int(scores.max())
    leaders = np.flatnonzero(scores == maximum)
    return candidates[int(leaders[0])] if len(leaders) == 1 else None


def 자기시험():
    states = np.asarray([[1, 1, -1, -1], [1, -1, 1, -1], [-1, 1, -1, 1], [-1, -1, 1, 1]], np.int8)
    codes = states.copy()
    targets = np.arange(4, dtype=np.int32)
    groups = {1: np.arange(4, dtype=np.int32)}
    a, b, audit = 국소학습(states, targets, codes, groups, torch.device("cpu"), 1)
    if not audit["integer_grid"] or not audit["bounded_pm7"]:
        raise AssertionError("공용 정수결합기 격자 자기시험 실패")
    if a.dtype != np.int8 or b.dtype != np.int8:
        raise AssertionError("공용 정수결합기 저장형 자기시험 실패")


def 실행(args):
    started = time.perf_counter()
    자기시험()
    train_words, test_words, split = 외부4천저메모리()
    if args.train_row_limit:
        train_words = train_words[: args.train_row_limit]
    if args.test_row_limit:
        test_words = test_words[: args.test_row_limit]

    original_vocabulary, _original_id, original_frequency = g271.build_vocabulary(train_words)
    word_to_address = {word: g300.토큰주소(word) for word in original_vocabulary}
    vocabulary = [word_to_address[word] for word in original_vocabulary]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    surface = dict(zip(vocabulary, original_vocabulary))
    frequency = collections.Counter(
        {word_to_address[word]: original_frequency[word] for word in original_vocabulary}
    )
    train_rows = g300.주소자료(train_words, word_to_address)
    test_rows = g300.주소자료(test_words, word_to_address)
    graph = g271.build_graph(train_rows, word_id)
    test_seen = g300.직접쌍(test_rows, word_id)
    nearby = g300.주소가까이(vocabulary, original_vocabulary, frequency)
    queries, query_audit = g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, args.query_limit, 씨앗 + 1
    )

    device = k104.configure_device(args.cpu)
    k104.seed_all(씨앗)
    model, probe, char2idx, _idx2char, _frame_table, anchor = k104.load_anchor(
        str(k104.DEFAULT_CHECKPOINT), device
    )
    del probe, _idx2char, _frame_table
    digest_before = a121.model_digest(model)
    path_equivalence = 원시경로동치감사(model, char2idx, device)
    codes, code_audit = 글몸열코드(model, original_vocabulary, device)

    train_states, train_targets, _train_keys, train_audit = 원시상태추출(
        train_words, word_to_address, word_id, model, device, args.batch_size
    )
    _labels, groups = g306.빈도층들(vocabulary, frequency)
    label_map, label_fixed = g306.빈도층뒤섞기(groups, len(vocabulary), 표지뒤섞기씨앗)
    context_order = 완전뒤섞기(len(train_states), 문맥뒤섞기씨앗)
    context_fixed = int(np.count_nonzero(
        context_order == np.arange(len(context_order), dtype=np.int32)
    ))

    arms = {}
    arms["주력"] = 국소학습(
        train_states, train_targets, codes, groups, device, 씨앗 + 10
    )
    arms["문맥뒤섞기"] = 국소학습(
        train_states, train_targets, codes, groups, device, 씨앗 + 10,
        state_order=context_order,
    )
    arms["표지뒤섞기"] = 국소학습(
        train_states, train_targets, codes, groups, device, 씨앗 + 11,
        label_map=label_map,
    )
    fixed_a, fixed_b = 고정배선(codes.shape[1])
    arms["고정배선"] = (fixed_a, fixed_b, {
        "observations": 0,
        "mistake_examples": 0,
        "mistake_rate": 0.0,
        "active_batches": 0,
        "weight_updates": 0,
        "weight_sign_change_rate": 0.0,
        "integer_grid": True,
        "bounded_pm7": True,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "tensor_carrier": "fixed int8 Walsh wiring",
    })

    wanted = collections.defaultdict(list)
    test_word_by_digest = dict(test_words)
    query_char_positions = {}
    for digest, pair_index, _source, _target, _candidates in queries:
        words = test_word_by_digest[digest]
        _text, positions, _targets, pair_indices = g306.문장본문과사건(
            words, word_to_address, word_id
        )
        pair_to_char = dict(zip(pair_indices, positions))
        if pair_index in pair_to_char:
            char_position = pair_to_char[pair_index]
            wanted[digest].append(char_position)
            query_char_positions[(digest, pair_index)] = char_position
    query_states, _query_targets, query_keys, query_state_audit = 원시상태추출(
        test_words, word_to_address, word_id, model, device, args.batch_size, wanted
    )
    state_by_key = dict(zip(query_keys, query_states))

    choices = {name: [] for name in ["주력", "문맥뒤섞기", "표지뒤섞기", "고정배선", "CCTC"]}
    targets = []
    sentence_groups = []
    executed = 0
    for digest, pair_index, source, target, candidates in queries:
        char_position = query_char_positions.get((digest, pair_index))
        state = state_by_key.get((digest, char_position)) if char_position is not None else None
        if state is None:
            continue
        for name in ("주력", "문맥뒤섞기", "표지뒤섞기", "고정배선"):
            a, b, _audit = arms[name]
            choices[name].append(결합선택(a, b, state, candidates, word_id, codes))
        maps = g271.contribution_maps(graph, source, candidates)
        baseline = g271.scores_from_maps(maps, candidates)
        choices["CCTC"].append(g271.unique_positive(baseline, candidates))
        targets.append(target)
        sentence_groups.append(digest)
        executed += 1

    digest_after = a121.model_digest(model)
    active = {
        name: sum(choice is not None for choice in values) / max(1, executed)
        for name, values in choices.items()
    }
    differences = {
        name: sum(a != b for a, b in zip(choices["주력"], choices[name])) / max(1, executed)
        for name in ("CCTC", "문맥뒤섞기", "표지뒤섞기", "고정배선")
    }
    address_audit = g300.주소감사(vocabulary, original_vocabulary)
    mechanism_gates = {
        "S1_integrity": (
            split["exact_j25_306p_overlap"] == 0
            and split["exact_prior_overlap"] == 0
            and split["exact_train_test_overlap"] == 0
            and query_audit["graph_pair_leaks"] == 0
            and query_audit["label_false_negatives"] == 0
            and address_audit["roundtrip_mismatches"] == 0
            and address_audit["address_collisions"] == 0
            and context_fixed == 0
        ),
        "S2_queries_ge_250": executed >= (250 if args.query_limit >= 시험질의수 else max(1, args.query_limit // 2)),
        "S3_open_glyph_code_coverage_and_collision": code_audit["coverage"] == 1.0 and code_audit["collisions"] == 0,
        "S4_raw_frame_path_exact_for_known_chars": all([
            path_equivalence["frame_table_equal"],
            path_equivalence["state_bit_exact"],
            path_equivalence["logit_bit_exact"],
        ]),
        "S5_main_weights_changed_ge_1pct": arms["주력"][2]["weight_sign_change_rate"] >= 0.01,
        "S6_integer_grid_and_bound": all(
            arms[name][2]["integer_grid"] and arms[name][2]["bounded_pm7"]
            for name in ("주력", "문맥뒤섞기", "표지뒤섞기")
        ),
        "S7_main_activation_ge_30pct": active["주력"] >= 0.30,
        "S8_main_differs_controls_ge_20pct": all(
            differences[name] >= 0.20 for name in ("CCTC", "문맥뒤섞기", "표지뒤섞기")
        ),
        "S9_each_learning_arm_updates_ge_256_examples": all(
            arms[name][2]["mistake_examples"] >= 256
            for name in ("주력", "문맥뒤섞기", "표지뒤섞기")
        ),
        "S10_checkpoint_frozen": digest_before == digest_after,
    }
    development_smoke = bool(args.train_row_limit or args.test_row_limit or args.query_limit < 시험질의수)
    answer_open = all(mechanism_gates.values()) or args.force_score_smoke
    accuracy = strongest_control = bootstrap = performance_gates = None
    if answer_open:
        outcomes = {
            name: [int(choice == target) for choice, target in zip(values, targets)]
            for name, values in choices.items()
        }
        accuracy = {
            name: 100.0 * sum(values) / max(1, len(values))
            for name, values in outcomes.items()
        }
        control_names = ["CCTC", "문맥뒤섞기", "표지뒤섞기", "고정배선"]
        strongest_control = max(control_names, key=lambda name: (accuracy[name], name))
        bootstrap = g244.sentence_bootstrap(
            outcomes, sentence_groups, "주력", strongest_control, 씨앗 + 900, reps=5_000
        )
        gain = accuracy["주력"] - accuracy[strongest_control]
        performance_gates = {
            "P1_gain_over_strongest_control_ge_5pp": gain >= 5.0,
            "P2_sentence_bootstrap_ci_low_gt_zero": bootstrap["ci95"][0] > 0,
            "P3_main_above_chance": accuracy["주력"] > 12.5,
            "P4_checkpoint_frozen": digest_before == digest_after,
        }

    passed = (
        not development_smoke
        and all(mechanism_gates.values())
        and performance_gates is not None
        and all(performance_gates.values())
    )
    payload = {
        "code_version": 코드판,
        "status": "DEVELOPMENT_SMOKE" if development_smoke else "EXTERNAL_ONE_PERCENT_PREFLIGHT",
        "verdict": (
            "GLIM3_307P_SHARED_CONTEXT_GLYPH_LOCAL_COUPLING_PREFLIGHT_PASS"
            if passed else
            "GLIM3_307P_DEVELOPMENT_SMOKE_COMPLETE"
            if development_smoke else
            "GLIM3_307P_MECHANISM_FAIL_NO_SCORE"
            if not all(mechanism_gates.values()) else
            "GLIM3_307P_PERFORMANCE_FAIL"
        ),
        "configuration": {
            "train_rows": len(train_words),
            "test_rows": len(test_words),
            "queries": executed,
            "device": str(device),
            "batch_size": args.batch_size,
            "hidden_width": 숨은폭,
            "weight_shape_each": [숨은폭, int(codes.shape[1])],
            "saturation": 포화,
            "training_batch": 학습묶음,
            "epochs": 1,
            "per_word_learned_rows": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "executed_packed_xnor": 0,
        },
        "provenance": {
            "card_sha256": 파일해시(카드),
            "code_sha256": 파일해시(Path(__file__)),
            "checkpoint_sha256": 파일해시(Path(k104.DEFAULT_CHECKPOINT)),
            "external_archive_sha256": split["archive_sha256"],
        },
        "audit": {
            "split": split,
            "query": query_audit,
            "executed_queries": executed,
            "train_state_extraction": train_audit,
            "query_state_extraction": query_state_audit,
            "path_equivalence": path_equivalence,
            "glyph_code": code_audit,
            "address": address_audit,
            "label_derangement_fixed_words": label_fixed,
            "context_derangement_fixed_events": context_fixed,
            "checkpoint_digest_before": digest_before,
            "checkpoint_digest_after": digest_after,
            "checkpoint_anchor": anchor,
        },
        "learning_audit": {name: arm[2] for name, arm in arms.items()},
        "mechanism": {
            "activation_rates": active,
            "choice_difference_rates": differences,
            "gates": mechanism_gates,
            "answer_open": answer_open,
        },
        "accuracy_percent": accuracy,
        "strongest_control": strongest_control,
        "bootstrap_vs_strongest_control": bootstrap,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": [
            "외부 자연문에서 어휘별 학습행 없는 공용 문맥-글몸 결합기만 검증한다.",
            "float32는 정확 정수값 운반체이며 실제 packed-XNOR 실행으로 세지 않는다.",
            "자유생성과 본체 상태학습 완료는 아직 주장하지 않는다.",
        ],
    }
    원자저장(payload, Path(args.results))
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-row-limit", type=int, default=0)
    p.add_argument("--test-row-limit", type=int, default=0)
    p.add_argument("--query-limit", type=int, default=시험질의수)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force-score-smoke", action="store_true")
    p.add_argument("--results", default=str(결과))
    return p


if __name__ == "__main__":
    result = 실행(parser().parse_args())
    print(json.dumps({
        "verdict": result["verdict"],
        "queries": result["audit"]["executed_queries"],
        "mechanism_gates": result["mechanism"]["gates"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "performance_gates": result["performance_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
