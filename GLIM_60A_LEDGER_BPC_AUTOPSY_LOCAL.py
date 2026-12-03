#!/usr/bin/env python3
"""GLIM60A: 정제 2G 고정 1,024창에서 55F 장부 되먹임의 BPC 누수를 해부한다.

이 파일은 새 후보를 고르거나 승격하지 않는다. 기존 GLIM60 장부 단독
갈래의 손실을 장부 점수 부호·세기·위치·원본 난이도별로 분해하고,
시간 뒤섞기와 부호 뒤집기를 맞대기 진단으로만 기록한다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

import GLIM_60_COLAB as g


실험이름 = "GLIM60A_LEDGER_BPC_LEAK_AUTOPSY"
기대_출발_SHA256 = g.기대_출발SHA256
기대_말뭉치_SHA256 = g.기대_말뭉치_SHA256
기대_말뭉치_바이트 = g.기대_말뭉치_바이트
기대_말뭉치_글자수 = g.기대_말뭉치_글자수
기대_원본_BPC = 2.9125728549401857
기대_장부_BPC = 2.914463411083221
재현_허용오차 = 0.0002


def 파일_SHA256(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def 고정_검증시작점(
    corpus_length: int,
    sequence_length: int,
    windows: int,
) -> np.ndarray:
    split = int(corpus_length * 0.9)
    last = corpus_length - sequence_length - 1
    count = min(windows, max(0, last - split + 1))
    if count <= 0:
        raise ValueError("검증창을 만들 수 없다")
    return np.linspace(split, last, num=count, dtype=np.int64)


def _정확히_문자읽기(handle: Any, count: int) -> str:
    pieces: list[str] = []
    remaining = int(count)
    while remaining > 0:
        chunk = handle.read(min(1 << 20, remaining))
        if not chunk:
            raise EOFError(f"말뭉치가 예상보다 {remaining:,}글자 짧다")
        pieces.append(chunk)
        remaining -= len(chunk)
    return "".join(pieces)


def _정확히_문자건너뛰기(handle: Any, count: int) -> None:
    """건너뛸 문자를 메모리에 쌓지 않고 읽는 즉시 버린다."""
    remaining = int(count)
    while remaining > 0:
        chunk = handle.read(min(1 << 20, remaining))
        if not chunk:
            raise EOFError(f"말뭉치가 예상보다 {remaining:,}글자 짧다")
        remaining -= len(chunk)


def 고정창_흐름추출(
    corpus_path: Path,
    starts: np.ndarray,
    sequence_length: int,
    char_to_id: dict[str, int],
) -> tuple[np.ndarray, dict[str, int]]:
    """거대 말뭉치를 메모리에 올리지 않고 문자 위치가 정확한 창만 뽑는다."""
    row_length = sequence_length + 1
    bank = np.empty((len(starts), row_length), dtype=np.uint16)
    current_position = 0
    unknown = 0
    with corpus_path.open("r", encoding="utf-8", newline="") as handle:
        for row_index, raw_start in enumerate(starts):
            start = int(raw_start)
            if start < current_position:
                raise ValueError("고정 시작점은 앞에서 뒤로 증가해야 한다")
            skip = start - current_position
            if skip:
                _정확히_문자건너뛰기(handle, skip)
                current_position += skip
            text = _정확히_문자읽기(handle, row_length)
            current_position += row_length
            encoded = np.fromiter(
                (char_to_id.get(character, 0) for character in text),
                dtype=np.uint16,
                count=row_length,
            )
            bank[row_index] = encoded
            unknown += int(np.count_nonzero(encoded == 0))
    return bank, {"unknown_tokens": unknown, "tokens": int(bank.size)}


def 고정창_읽기또는생성(
    corpus_path: Path,
    cache_path: Path,
    starts: np.ndarray,
    sequence_length: int,
    char_to_id: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    metadata_path = cache_path.with_suffix(cache_path.suffix + ".json")
    expected = {
        "corpus_sha256": 기대_말뭉치_SHA256,
        "sequence_length": sequence_length,
        "windows": len(starts),
        "first_start": int(starts[0]),
        "last_start": int(starts[-1]),
    }
    if cache_path.is_file() and metadata_path.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        bank = np.load(cache_path, mmap_mode="r")
        if (
            all(metadata.get(key) == value for key, value in expected.items())
            and bank.shape == (len(starts), sequence_length + 1)
            and bank.dtype == np.uint16
        ):
            return bank, {**metadata, "cache_reused": True}
    bank, extraction = 고정창_흐름추출(
        corpus_path, starts, sequence_length, char_to_id
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, bank)
    metadata = {**expected, **extraction, "cache_reused": False}
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return np.load(cache_path, mmap_mode="r"), metadata


def 장부점수_읽기또는생성(
    bank: np.ndarray,
    cache_path: Path,
    id_to_char: dict[int, str],
    integration: dict[str, Any],
) -> np.ndarray:
    expected_shape = (bank.shape[0], bank.shape[1] - 1)
    if cache_path.is_file():
        score = np.load(cache_path, mmap_mode="r")
        if score.shape == expected_shape and score.dtype == np.float32:
            return score
    ledger = {
        str(key): float(value)
        for key, value in integration["ledger"].items()
    }
    lengths = tuple(int(value) for value in integration["fragment_lengths"])
    span = int(integration["ledger_span"])
    scale = float(integration["ledger_score_scale"])
    score = np.empty(expected_shape, dtype=np.float32)
    for row_index in range(bank.shape[0]):
        text = "".join(
            id_to_char.get(int(token), "")
            for token in np.asarray(bank[row_index, :-1])
        )
        raw = g.굴림점수열(text, ledger, lengths, span)
        score[row_index] = np.asarray(
            [math.tanh(value / max(scale, 1.0e-6)) for value in raw],
            dtype=np.float32,
        )
        if (row_index + 1) % 64 == 0:
            print(f"[SCORE] {row_index + 1}/{bank.shape[0]}", flush=True)
    np.save(cache_path, score)
    return np.load(cache_path, mmap_mode="r")


def _손실(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    selected = logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return torch.logsumexp(logits, dim=-1) - selected


def 손실_계산(
    model: g.GLIM60언어모형,
    bank: np.ndarray,
    score_bank: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    names = ("원본", "정렬", "시간뒤섞기", "부호뒤집기", "세기025", "세기050", "세기075")
    rows = bank.shape[0]
    length = bank.shape[1] - 1
    losses = {
        name: np.empty((rows, length), dtype=np.float32) for name in names
    }
    aligned_score = np.asarray(score_bank, dtype=np.float32)
    deranged_score = np.roll(aligned_score, shift=(1, 17), axis=(0, 1))
    direction = model.ledger_feedback.direction.detach().float()
    logit_direction = model.head.weight.detach().float() @ direction
    exact_feedback_max_abs = 0.0

    for begin in range(0, rows, batch_size):
        end = min(begin + batch_size, rows)
        x = torch.from_numpy(
            np.asarray(bank[begin:end, :-1], dtype=np.int64)
        ).to(device)
        y = torch.from_numpy(
            np.asarray(bank[begin:end, 1:], dtype=np.int64)
        ).to(device)
        score = torch.from_numpy(
            np.array(aligned_score[begin:end], copy=True)
        ).to(device)
        deranged = torch.from_numpy(
            np.array(deranged_score[begin:end], copy=True)
        ).to(device)
        with torch.inference_mode(), g.자동정밀도(device):
            hidden = model.숨은상태(
                x, ledger_score=None, 사건켜기=False, 장부켜기=False
            )
            base_logits = model.head(hidden).float()
            feedback_logits = {
                "정렬": model.head(
                    model.ledger_feedback(hidden, score)
                ).float(),
                "시간뒤섞기": model.head(
                    model.ledger_feedback(hidden, deranged)
                ).float(),
                "부호뒤집기": model.head(
                    model.ledger_feedback(hidden, -score)
                ).float(),
                "세기025": model.head(
                    model.ledger_feedback(hidden, 0.25 * score)
                ).float(),
                "세기050": model.head(
                    model.ledger_feedback(hidden, 0.50 * score)
                ).float(),
                "세기075": model.head(
                    model.ledger_feedback(hidden, 0.75 * score)
                ).float(),
            }
            algebra_feedback = base_logits + (
                score.unsqueeze(-1)
                * logit_direction.view(1, 1, -1)
            )
            exact_feedback_max_abs = max(
                exact_feedback_max_abs,
                float(
                    (
                        feedback_logits["정렬"] - algebra_feedback
                    ).abs().max().cpu()
                ),
            )
            variant_tensors = {
                "원본": _손실(base_logits, y),
                **{
                    name: _손실(value, y)
                    for name, value in feedback_logits.items()
                },
            }
        for name, value in variant_tensors.items():
            losses[name][begin:end] = value.float().cpu().numpy()
        if end % 32 == 0 or end == rows:
            print(f"[MODEL] {end}/{rows}", flush=True)
        del x, y, score, deranged, hidden, base_logits, feedback_logits
    return losses, {
        "feedback_algebra_max_abs": exact_feedback_max_abs,
        "logit_direction_l2": float(logit_direction.norm().cpu()),
        "logit_direction_abs_max": float(logit_direction.abs().max().cpu()),
    }


def _요약(values: np.ndarray) -> dict[str, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {"count": 0}
    return {
        "count": int(finite.size),
        "mean": float(finite.mean(dtype=np.float64)),
        "median": float(np.median(finite)),
        "p10": float(np.quantile(finite, 0.10)),
        "p90": float(np.quantile(finite, 0.90)),
        "positive_fraction": float(np.mean(finite > 0)),
    }


def _마스크표(
    delta: np.ndarray,
    masks: Iterable[tuple[str, np.ndarray]],
) -> dict[str, dict[str, float]]:
    return {
        name: _요약(delta[mask])
        for name, mask in masks
    }


def 층별_부검(
    score: np.ndarray,
    losses: dict[str, np.ndarray],
) -> dict[str, Any]:
    base = losses["원본"]
    aligned_delta = losses["정렬"] - base
    nonzero_abs = np.abs(score[score != 0])
    abs_edges = (
        np.quantile(nonzero_abs, [0.25, 0.50, 0.75])
        if nonzero_abs.size
        else np.asarray([0.0, 0.0, 0.0])
    )
    base_edges = np.quantile(base, [0.25, 0.50, 0.75])
    position = np.broadcast_to(
        np.arange(score.shape[1], dtype=np.int64), score.shape
    )
    third = score.shape[1] // 3

    sign_masks = (
        ("점수0", score == 0),
        ("양수", score > 0),
        ("음수", score < 0),
    )
    abs_score = np.abs(score)
    abs_masks = (
        ("0", score == 0),
        ("Q1", (score != 0) & (abs_score <= abs_edges[0])),
        ("Q2", (abs_score > abs_edges[0]) & (abs_score <= abs_edges[1])),
        ("Q3", (abs_score > abs_edges[1]) & (abs_score <= abs_edges[2])),
        ("Q4", abs_score > abs_edges[2]),
    )
    segment_masks = (
        ("앞", position < third),
        ("가운데", (position >= third) & (position < 2 * third)),
        ("뒤", position >= 2 * third),
    )
    difficulty_masks = (
        ("쉬움Q1", base <= base_edges[0]),
        ("Q2", (base > base_edges[0]) & (base <= base_edges[1])),
        ("Q3", (base > base_edges[1]) & (base <= base_edges[2])),
        ("어려움Q4", base > base_edges[2]),
    )
    flattened_score = score.reshape(-1).astype(np.float64)
    flattened_delta = aligned_delta.reshape(-1).astype(np.float64)
    if np.std(flattened_score) > 0 and np.std(flattened_delta) > 0:
        correlation = float(
            np.corrcoef(flattened_score, flattened_delta)[0, 1]
        )
        abs_correlation = float(
            np.corrcoef(
                np.abs(flattened_score), flattened_delta
            )[0, 1]
        )
    else:
        correlation = float("nan")
        abs_correlation = float("nan")

    window_delta_bpc = aligned_delta.mean(axis=1) / math.log(2.0)
    return {
        "coverage_nonzero": float(np.mean(score != 0)),
        "score_abs_quartile_edges": [float(value) for value in abs_edges],
        "base_loss_quartile_edges": [float(value) for value in base_edges],
        "by_score_sign_delta_ce": _마스크표(aligned_delta, sign_masks),
        "by_abs_score_delta_ce": _마스크표(aligned_delta, abs_masks),
        "by_segment_delta_ce": _마스크표(aligned_delta, segment_masks),
        "by_base_difficulty_delta_ce": _마스크표(
            aligned_delta, difficulty_masks
        ),
        "score_delta_ce_correlation": correlation,
        "abs_score_delta_ce_correlation": abs_correlation,
        "window_delta_bpc": _요약(window_delta_bpc),
    }


def 전체_BPC(losses: dict[str, np.ndarray]) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    baseline = float(losses["원본"].mean(dtype=np.float64))
    for name, values in losses.items():
        ce = float(values.mean(dtype=np.float64))
        result[name] = {
            "ce": ce,
            "bpc": ce / math.log(2.0),
            "delta_bpc_vs_original": (ce - baseline) / math.log(2.0),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument(
        "--corpus",
        default=r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt",
    )
    parser.add_argument("--windows", type=int, default=1024)
    parser.add_argument("--sequence-length", type=int, default=1792)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument(
        "--window-cache",
        default="glim_60a_2g_fixed_1024_windows.npy",
    )
    parser.add_argument(
        "--score-cache",
        default="glim_60a_2g_fixed_1024_scores.npy",
    )
    parser.add_argument(
        "--output",
        default="glim_60a_ledger_bpc_autopsy_results.json",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    started = time.time()

    checkpoint = Path(args.checkpoint).resolve()
    corpus = Path(args.corpus)
    output = Path(args.output).resolve()
    cache = Path(args.window_cache).resolve()
    score_cache = Path(args.score_cache).resolve()
    if corpus.stat().st_size != 기대_말뭉치_바이트:
        raise RuntimeError("정제 2G 말뭉치 바이트 수가 다르다")
    corpus_sha = 파일_SHA256(corpus)
    if corpus_sha != 기대_말뭉치_SHA256:
        raise RuntimeError("정제 2G 말뭉치 SHA256이 다르다")

    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    loaded = g.모형_읽기(checkpoint, device)
    if loaded.source_sha256 != 기대_출발_SHA256:
        raise RuntimeError("GLIM50 출발 SHA256이 다르다")
    chars = list(loaded.source_payload["vocab_chars"])
    char_to_id = {
        character: index for index, character in enumerate(chars, start=1)
    }
    id_to_char = {
        index: character for index, character in enumerate(chars, start=1)
    }
    starts = 고정_검증시작점(
        기대_말뭉치_글자수, args.sequence_length, args.windows
    )
    bank, bank_metadata = 고정창_읽기또는생성(
        corpus, cache, starts, args.sequence_length, char_to_id
    )
    score = 장부점수_읽기또는생성(
        bank, score_cache, id_to_char, loaded.integration
    )
    losses, direction_audit = 손실_계산(
        loaded.model, bank, score, device, args.batch_size
    )
    bpc = 전체_BPC(losses)
    layers = 층별_부검(np.asarray(score), losses)

    gates = {
        "checkpoint_sha_exact": loaded.source_sha256 == 기대_출발_SHA256,
        "corpus_sha_exact": corpus_sha == 기대_말뭉치_SHA256,
        "windows_exact_1024": len(bank) == 1024,
        "sequence_exact_1792": bank.shape[1] - 1 == 1792,
        "original_bpc_reproduced": abs(
            bpc["원본"]["bpc"] - 기대_원본_BPC
        ) <= 재현_허용오차,
        "ledger_bpc_reproduced": abs(
            bpc["정렬"]["bpc"] - 기대_장부_BPC
        ) <= 재현_허용오차,
        "finite_all": all(
            np.isfinite(values).all() for values in losses.values()
        ),
    }
    report = {
        "experiment_name": 실험이름,
        "question": (
            "55F 장부 읽기는 살았는데 현재 숨은상태 되먹임은 "
            "어느 위치와 조건에서 BPC를 잃는가"
        ),
        "claim_boundary": (
            "기존 2G 실패의 기전 부검이다. 세기·문턱·부호 변형을 "
            "새 후보로 승격하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": loaded.source_sha256,
        "corpus": str(corpus),
        "corpus_sha256": corpus_sha,
        "data": {
            **bank_metadata,
            "sequence_length": args.sequence_length,
            "windows": len(bank),
            "prediction_tokens": int(len(bank) * args.sequence_length),
        },
        "bpc": bpc,
        "direction": direction_audit,
        "layers": layers,
        "gates": gates,
        "verdict": (
            "GLIM60A_AUTOPSY_COMPLETE"
            if all(gates.values())
            else "GLIM60A_AUTOPSY_INVALID"
        ),
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[BPC] " + json.dumps(bpc, ensure_ascii=False), flush=True)
    print(
        "[SIGN] "
        + json.dumps(
            layers["by_score_sign_delta_ce"], ensure_ascii=False
        ),
        flush=True,
    )
    print(
        f"[VERDICT] {report['verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}",
        flush=True,
    )
    print(f"[RESULTS] {output}", flush=True)


if __name__ == "__main__":
    main()
