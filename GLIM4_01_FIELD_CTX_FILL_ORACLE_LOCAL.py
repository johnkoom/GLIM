#!/usr/bin/env python3
"""Oracle: do longer Hangul-field contexts stay empty at 1M and fill at 10M?

Does not mix into 4-01. Does not retune FIPP order-2. Reports, for orders
3 and 4, how often the val sample has context count >= MIN and the
independent-field P_sa of the true next syllable.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FIELD_CTX_FILL_ORACLE_1M10M.json"
MIN_CTX = 8


def field_key(kind, cho, jung, jong):
    if int(kind) != 1:
        return (0, int(cho), 0, 0)
    return (1, int(cho), int(jung), int(jong))


def keys_of(ids, codes, lengths):
    kind, cho, jung, jong = encode_fields(ids, codes, lengths)
    return [field_key(kind[i], cho[i], jung[i], jong[i]) for i in range(len(ids))]


def count_order(keys, order):
    store = {}
    for i in range(order, len(keys)):
        ctx = tuple(keys[i - order:i])
        nxt = keys[i]
        node = store.get(ctx)
        if node is None:
            node = {"n": 0, "hang": 0, "cho": Counter(), "jung": Counter(), "jong": Counter(), "spec": Counter()}
            store[ctx] = node
        node["n"] += 1
        if nxt[0] == 1:
            node["hang"] += 1
            node["cho"][nxt[1]] += 1
            node["jung"][nxt[2]] += 1
            node["jong"][nxt[3]] += 1
        else:
            node["spec"][nxt[1]] += 1
    return store


def p_indep(node, nxt):
    n = node["n"]
    if nxt[0] != 1:
        return node["spec"].get(nxt[1], 0) / n
    hang = node["hang"]
    if hang <= 0:
        return 0.0
    return (
        (hang / n)
        * (node["cho"].get(nxt[1], 0) / hang)
        * (node["jung"].get(nxt[2], 0) / hang)
        * (node["jong"].get(nxt[3], 0) / hang)
    )


def eval_order(store, val_keys, selected, order):
    hit = 0
    psa_sum = 0.0
    n = 0
    for pos in selected.tolist():
        i = int(pos)
        if i < order:
            continue
        n += 1
        ctx = tuple(val_keys[i - order:i])
        node = store.get(ctx)
        if node is None or node["n"] < MIN_CTX:
            continue
        hit += 1
        psa_sum += p_indep(node, val_keys[i])
    return {
        "eligible": n,
        "fill_rate": hit / n if n else 0.0,
        "mean_psa_filled": psa_sum / hit if hit else 0.0,
        "n_ctx": len(store),
    }


def run_scale(train_chars, val, selected, true_codes, true_lengths, payload):
    train = payload["train"].astype(np.int64, copy=False)[:train_chars]
    train_keys = keys_of(train, true_codes, true_lengths)
    val_keys = keys_of(val, true_codes, true_lengths)
    out = {}
    for order in (3, 4):
        store = count_order(train_keys, order)
        out[f"order{order}"] = eval_order(store, val_keys, selected, order)
        print(
            f"[FILL] n={train_chars} order={order} fill={out[f'order{order}']['fill_rate']:.3f} "
            f"psa={out[f'order{order}']['mean_psa_filled']:.4f} ctx={out[f'order{order}']['n_ctx']}",
            flush=True,
        )
        del store
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--linspace-start", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    result = {
        "schema": "GLIM4_01_FIELD_CTX_FILL_V1",
        "verdict": "ORACLE_FIELD_CTX_FILL",
        "config": {
            "min_ctx": MIN_CTX,
            "val_chars": args.val_chars,
            "sample_positions": int(len(selected)),
        },
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        print(f"[FILL] train={n}", flush=True)
        result["scales"][str(n)] = run_scale(n, val, selected, true_codes, true_lengths, payload)
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_FIELD_CTX_FILL", flush=True)


if __name__ == "__main__":
    main()
