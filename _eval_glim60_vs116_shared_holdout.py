"""Fair GLIM60 vs GLIM116 evaluation on their shared unseen corpus2 tail.

GLIM60's historical fixed windows start in the final 10% of corpus2.  GLIM116
trained through all but the final 2M characters, so evaluating GLIM116 on those
historical windows would leak training text.  This evaluator instead runs the
frozen GLIM60 language body on GLIM116's final-2M validation cache.  That region
was unseen by both models.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_60_COLAB as g60


ROOT = Path(__file__).resolve().parent
DEFAULT_GLIM60 = ROOT / "glim_50_finite_role_replay_2g_ep1.pt"
DEFAULT_VAL = Path(r"G:\내 드라이브\GLIM116\glim_116_val_ids.npy")
DEFAULT_CHARS = Path(r"G:\내 드라이브\GLIM116\glim_116_chars.json")
DEFAULT_116_RESULT = Path(
    r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g_look_results.json"
)
DEFAULT_OUTPUT = ROOT / "glim_116_vs_glim60_shared_holdout.json"

CORPUS_CHARACTERS = 962_723_852
GLIM116_TRAIN_CHARACTERS = 960_723_852
GLIM60_TRAIN_CHARACTERS = int(CORPUS_CHARACTERS * 0.9)
SEQ_LEN = 512
WINDOWS = 512
SEED = 1061


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def fixed_starts(length: int) -> np.ndarray:
    starts = np.arange(0, length - SEQ_LEN - 1, SEQ_LEN, dtype=np.int64)
    if len(starts) > WINDOWS:
        rng = np.random.RandomState(SEED)
        starts = np.sort(rng.choice(starts, WINDOWS, replace=False))
    return starts


def starts_sha256(starts: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(starts, dtype="<i8").tobytes()).hexdigest()


def map_116_to_glim60(
    val_116: np.ndarray,
    chars_116: list[str],
    chars_60: str,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not chars_116 or chars_116[0] != "<unk>":
        raise RuntimeError("GLIM116 vocabulary does not start with <unk>")
    to_60 = {character: index for index, character in enumerate(chars_60, start=1)}
    mapping = np.asarray(
        [0] + [to_60.get(character, 0) for character in chars_116[1:]],
        dtype=np.int32,
    )
    mapped = mapping[np.asarray(val_116)]
    source_unk = int(np.count_nonzero(val_116 == 0))
    mapped_unk = int(np.count_nonzero(mapped == 0))
    return mapped, {
        "glim116_vocab": len(chars_116),
        "glim60_vocab": len(chars_60) + 1,
        "glim116_unknown_tokens": source_unk,
        "glim60_unknown_tokens_after_mapping": mapped_unk,
        "shared_holdout_tokens": int(len(mapped)),
    }


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    values: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> dict[str, float | int]:
    model.eval()
    third = SEQ_LEN // 3
    totals = np.zeros(4, dtype=np.float64)
    counts = np.zeros(4, dtype=np.int64)
    top1 = 0
    top5 = 0
    token_count = 0
    started = time.time()
    for left in range(0, len(starts), batch_size):
        active = starts[left : left + batch_size]
        x = torch.from_numpy(
            np.stack([values[s : s + SEQ_LEN] for s in active])
        ).long().to(device)
        y = torch.from_numpy(
            np.stack([values[s + 1 : s + SEQ_LEN + 1] for s in active])
        ).long().to(device)
        with g60.autocast_context(device):
            logits = model(x)
        logits_float = logits.float()
        losses = F.cross_entropy(
            logits_float.reshape(-1, logits_float.shape[-1]),
            y.reshape(-1),
            reduction="none",
        ).view_as(y)
        totals[0] += float(losses.sum())
        counts[0] += losses.numel()
        totals[1] += float(losses[:, :third].sum())
        counts[1] += losses[:, :third].numel()
        totals[2] += float(losses[:, third : 2 * third].sum())
        counts[2] += losses[:, third : 2 * third].numel()
        totals[3] += float(losses[:, 2 * third :].sum())
        counts[3] += losses[:, 2 * third :].numel()
        top1 += int((logits_float.argmax(-1) == y).sum())
        top5 += int(
            (logits_float.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(-1).sum()
        )
        token_count += y.numel()
        done = min(left + batch_size, len(starts))
        if done == len(starts) or done % 64 == 0:
            print(f"[shared-eval] {done}/{len(starts)} windows", flush=True)
        del x, y, logits, logits_float, losses

    ce = float(totals[0] / counts[0])
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "ppl": math.exp(ce),
        "ce_front": float(totals[1] / counts[1]),
        "ce_mid": float(totals[2] / counts[2]),
        "ce_back": float(totals[3] / counts[3]),
        "top1": top1 / token_count,
        "top5": top5 / token_count,
        "tokens": int(token_count),
        "windows": int(len(starts)),
        "seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glim60", type=Path, default=DEFAULT_GLIM60)
    parser.add_argument("--val", type=Path, default=DEFAULT_VAL)
    parser.add_argument("--chars", type=Path, default=DEFAULT_CHARS)
    parser.add_argument("--glim116-result", type=Path, default=DEFAULT_116_RESULT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("shared full evaluation requires CUDA")
    print(f"[device] {torch.cuda.get_device_name(0)} batch={args.batch_size}")

    val_116 = np.load(args.val, mmap_mode="r")
    chars_116 = json.loads(args.chars.read_text(encoding="utf-8"))
    result_116 = json.loads(args.glim116_result.read_text(encoding="utf-8"))
    if len(val_116) != CORPUS_CHARACTERS - GLIM116_TRAIN_CHARACTERS:
        raise RuntimeError(f"unexpected GLIM116 validation length: {len(val_116)}")
    if int(result_116["config"]["seed"]) != SEED:
        raise RuntimeError("GLIM116 seed contract mismatch")
    if int(result_116["config"]["seq_len"]) != SEQ_LEN:
        raise RuntimeError("GLIM116 sequence contract mismatch")

    starts = fixed_starts(len(val_116))
    loaded = g60.모형_읽기(args.glim60.resolve(), device)
    chars_60 = loaded.source_payload["vocab_chars"]
    val_60, vocab_contract = map_116_to_glim60(val_116, chars_116, chars_60)
    if vocab_contract["glim116_unknown_tokens"] != 0:
        raise RuntimeError("GLIM116 shared holdout contains unknown targets")
    if vocab_contract["glim60_unknown_tokens_after_mapping"] != 0:
        raise RuntimeError("GLIM60 shared holdout contains unknown targets")

    metrics_60 = evaluate(
        loaded.model, val_60, starts, device, max(1, args.batch_size)
    )
    metrics_116 = result_116["metrics"]
    if int(metrics_116["windows"]) != len(starts):
        raise RuntimeError("GLIM116 stored full-eval window count mismatch")

    gap = float(metrics_60["bpc"] - metrics_116["bpc"])
    overlap = max(
        0,
        min(GLIM116_TRAIN_CHARACTERS, CORPUS_CHARACTERS)
        - GLIM60_TRAIN_CHARACTERS,
    )
    old_test_span = CORPUS_CHARACTERS - GLIM60_TRAIN_CHARACTERS
    payload = {
        "experiment": "GLIM60_VS_GLIM116_SHARED_UNSEEN_TAIL",
        "verdict": "GLIM116_SHARED_HOLDOUT_WIN" if gap > 0 else "GLIM60_SHARED_HOLDOUT_WIN",
        "fairness_contract": {
            "corpus_characters": CORPUS_CHARACTERS,
            "shared_holdout_global_region": [
                GLIM116_TRAIN_CHARACTERS,
                CORPUS_CHARACTERS,
            ],
            "shared_holdout_unseen_by_glim60": True,
            "shared_holdout_unseen_by_glim116": True,
            "seq_len": SEQ_LEN,
            "windows": len(starts),
            "tokens": len(starts) * SEQ_LEN,
            "seed": SEED,
            "starts_sha256": starts_sha256(starts),
            "val_ids_sha256": sha256_file(args.val),
            "vocabulary": vocab_contract,
            "historical_glim60_windows_invalid_for_glim116": {
                "reason": "GLIM116 trained inside GLIM60's historical final-10% test region",
                "overlap_characters": overlap,
                "historical_test_span_characters": old_test_span,
                "overlap_fraction": overlap / old_test_span,
            },
        },
        "checkpoints": {
            "glim60": str(args.glim60.resolve()),
            "glim60_sha256": loaded.source_sha256,
            "glim116_result": str(args.glim116_result.resolve()),
        },
        "glim60_on_shared_holdout": metrics_60,
        "glim116_on_shared_holdout": metrics_116,
        "comparison": {
            "glim116_gain_bpc": gap,
            "glim116_relative_bpc_improvement": gap / float(metrics_60["bpc"]),
        },
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[GLIM60] " + json.dumps(metrics_60, ensure_ascii=False))
    print("[GLIM116] " + json.dumps(metrics_116, ensure_ascii=False))
    print(
        f"[RESULT] gain={gap:+.6f} BPC "
        f"relative={payload['comparison']['glim116_relative_bpc_improvement']:+.2%}"
    )
    print(f"[SAVE] {args.output.resolve()}")


if __name__ == "__main__":
    main()
