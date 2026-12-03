#!/usr/bin/env python3
"""Oracle: can anything *outside* last-64 split hole-key collisions?

Data-processing: H(next|f(last-64)) >= H(next|last-64). Recoding the
64 bits cannot help. This measures the first fully-outside character:
token ID vs 713 cho vs frequency-binned SHUFFLE cho, at 30M only.
Not a body. Not a far-field table license.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from numba import njit, types
from numba.typed import Dict

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_OUTSIDE_SPLIT_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
TRAIN_N = 30_000_000


@njit
def occupancy_and_outside(ids, lengths, pos):
    bits = 0
    full = 0
    cursor = pos - 1
    while cursor >= 0:
        length = int(lengths[int(ids[cursor])])
        if bits + length <= g712.LONG_ORDER:
            bits += length
            full += 1
            cursor -= 1
        else:
            break
    outside = cursor - 1
    return full, bits, outside


@njit
def val_occupancy(ids, lengths, selected):
    n = len(selected)
    full = np.zeros(n, dtype=np.int32)
    bits = np.zeros(n, dtype=np.int32)
    outside = np.full(n, -1, dtype=np.int32)
    outside_id = np.full(n, -1, dtype=np.int32)
    for index in range(n):
        pos = int(selected[index])
        f, b, o = occupancy_and_outside(ids, lengths, pos)
        full[index] = f
        bits[index] = b
        outside[index] = o
        if o >= 0:
            outside_id[index] = int(ids[o])
    return full, bits, outside, outside_id


@njit
def boundary_rollings(ids, codes, lengths, selected):
    rolling = np.uint64(0)
    bits_seen = 0
    keys = np.zeros(len(selected), dtype=np.uint64)
    ready = np.zeros(len(selected), dtype=np.uint8)
    cursor = 0
    for position in range(len(ids)):
        if cursor < len(selected) and position == int(selected[cursor]):
            keys[cursor] = rolling
            ready[cursor] = 1 if bits_seen >= g712.LONG_ORDER else 0
            cursor += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return keys, ready


@njit
def collect_matches(ids, codes, lengths, key_to_slot):
    hits = 0
    rolling = np.uint64(0)
    bits_seen = 0
    for position in range(len(ids) - 1):
        if bits_seen >= g712.LONG_ORDER and rolling in key_to_slot:
            hits += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    slots = np.empty(hits, dtype=np.int32)
    nexts = np.empty(hits, dtype=np.int32)
    outs = np.empty(hits, dtype=np.int32)
    rolling = np.uint64(0)
    bits_seen = 0
    cursor = 0
    for position in range(len(ids) - 1):
        if bits_seen >= g712.LONG_ORDER and rolling in key_to_slot:
            f, _b, o = occupancy_and_outside(ids, lengths, position)
            slots[cursor] = int(key_to_slot[rolling])
            nexts[cursor] = int(ids[position])
            outs[cursor] = int(ids[o]) if o >= 0 else -1
            cursor += 1
        token = int(ids[position])
        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
            bits_seen += 1
    return slots, nexts, outs


def entropy_from_counts(counts):
    total = float(sum(counts.values()))
    if total <= 0:
        return 0.0, 0.0
    ent = 0.0
    for value in counts.values():
        p = value / total
        ent -= p * np.log2(p)
    return ent, total


def point_stats(nexts, true_id):
    if len(nexts) == 0:
        return None
    counts = defaultdict(int)
    for token in nexts:
        counts[int(token)] += 1
    ent, total = entropy_from_counts(counts)
    return {
        "entropy": ent,
        "n": total,
        "p_true": counts[int(true_id)] / total,
        "distinct": float(len(counts)),
    }


def pack_slice(mask, ready, full, bits, rows):
    idx = [i for i in np.flatnonzero(mask).tolist() if int(ready[i]) == 1]
    if not idx:
        return {"n": 0.0}
    out = {
        "n": float(len(idx)),
        "mean_full_chars": float(np.mean([full[i] for i in idx])),
        "mean_bits_inside": float(np.mean([bits[i] for i in idx])),
    }
    for name in ("key", "key_id", "key_cho", "key_shuf"):
        ents = []
        p_true = []
        ns = []
        for i in idx:
            row = rows[i].get(name)
            if row is None:
                continue
            ents.append(row["entropy"])
            p_true.append(row["p_true"])
            ns.append(row["n"])
        if ents:
            out[f"{name}_n_points"] = float(len(ents))
            out[f"{name}_mean_entropy"] = float(np.mean(ents))
            out[f"{name}_mean_p_true"] = float(np.mean(p_true))
            out[f"{name}_mean_matches"] = float(np.mean(ns))
    if "key_mean_entropy" in out and "key_id_mean_entropy" in out:
        out["drop_id"] = out["key_mean_entropy"] - out["key_id_mean_entropy"]
        out["drop_cho"] = out["key_mean_entropy"] - out.get("key_cho_mean_entropy", out["key_mean_entropy"])
        out["drop_shuf"] = out["key_mean_entropy"] - out.get("key_shuf_mean_entropy", out["key_mean_entropy"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=TRAIN_N)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    points = np.load(args.points)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    t64_rank = points["t64_rank"]
    g30 = points["rank_30000000"]
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    train = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    freq = np.bincount(train, minlength=len(chars))
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, freq, 40_164_010, True,
    )
    kind = np.zeros(len(chars), dtype=np.int64)
    cho = np.zeros(len(chars), dtype=np.int64)
    shuf_cho = np.zeros(len(chars), dtype=np.int64)
    for index in range(len(chars)):
        kind[index], cho[index], _jung, _jong = parse_fields(true_codes[index], int(true_lengths[index]))
        _sk, shuf_cho[index], _sj, _so = parse_fields(shuf_codes[index], int(shuf_lengths[index]))
    keys, ready = boundary_rollings(val, true_codes, true_lengths, selected)
    full, bits, _outside, outside_id = val_occupancy(val, true_lengths, selected)
    unique, slots = np.unique(keys, return_inverse=True)
    key_to_slot = Dict.empty(key_type=types.uint64, value_type=types.int32)
    for index, key in enumerate(unique.tolist()):
        key_to_slot[np.uint64(key)] = np.int32(index)
    print(f"[OS] unique_keys={len(unique)} train={args.train_chars}", flush=True)
    m_slots, m_nexts, m_outs = collect_matches(train, true_codes, true_lengths, key_to_slot)
    print(f"[OS] matches={len(m_slots)}", flush=True)
    by_key = defaultdict(list)
    by_id = defaultdict(list)
    by_cho = defaultdict(list)
    by_shuf = defaultdict(list)
    for slot, nxt, out_id in zip(m_slots.tolist(), m_nexts.tolist(), m_outs.tolist()):
        by_key[int(slot)].append(int(nxt))
        if int(out_id) >= 0:
            by_id[(int(slot), int(out_id))].append(int(nxt))
            by_cho[(int(slot), int(cho[int(out_id)]))].append(int(nxt))
            by_shuf[(int(slot), int(shuf_cho[int(out_id)]))].append(int(nxt))
    true_ids = val[selected]
    rows = []
    for index in range(len(selected)):
        slot = int(slots[index])
        tgt = int(true_ids[index])
        oid = int(outside_id[index])
        row = {"key": point_stats(by_key[slot], tgt)}
        if oid >= 0:
            row["key_id"] = point_stats(by_id[(slot, oid)], tgt)
            row["key_cho"] = point_stats(by_cho[(slot, int(cho[oid]))], tgt)
            row["key_shuf"] = point_stats(by_shuf[(slot, int(shuf_cho[oid]))], tgt)
        rows.append(row)
    hole = (g30 >= 11.0) & (t64_rank <= 10.0)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "rank1": g30 <= 1.0,
        "hole": hole,
        "hole_novel": hole & (labels == 3),
        "hole_after_space": hole & (labels == 3) & (word_idx == 1),
        "tail": g30 >= 11.0,
    }
    result = {
        "schema": "GLIM4_01_OUTSIDE_SPLIT_V1",
        "verdict": "ORACLE_OUTSIDE_SPLIT",
        "train_chars": args.train_chars,
        "unique_keys": int(len(unique)),
        "matches": int(len(m_slots)),
        "slices": {},
        "elapsed_seconds": 0.0,
    }
    for name, mask in slices.items():
        packed = pack_slice(mask, ready, full, bits, rows)
        result["slices"][name] = packed
        print(
            f"[OS] {name} full={packed.get('mean_full_chars')} "
            f"Hkey={packed.get('key_mean_entropy')} Hid={packed.get('key_id_mean_entropy')} "
            f"Hcho={packed.get('key_cho_mean_entropy')} Hshuf={packed.get('key_shuf_mean_entropy')} "
            f"drop_id={packed.get('drop_id')} drop_cho={packed.get('drop_cho')} drop_shuf={packed.get('drop_shuf')}",
            flush=True,
        )
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_OUTSIDE_SPLIT", flush=True)


if __name__ == "__main__":
    main()
