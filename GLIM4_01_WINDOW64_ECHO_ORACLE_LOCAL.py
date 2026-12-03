#!/usr/bin/env python3
"""Oracle: natural 64-character window copies and 713 field echoes.

Not a body. ctx4 showed the extra T64 slope is the 64-character window.
Discrete 713 prefix keys and far pairs did not own that window. This
asks what the locked 1024 points actually contain in that window:
exact token copies, and cho / cho+jung echoes of the target.

TRUE field echoes vs frequency-binned SHUFFLE. Exact copy is identity
and is reported separately, not as GLIM ownership. Pointer/kNN bodies
are not licensed by this file.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import space_mask_of, word_index
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WINDOW64_ECHO_ORACLE.json"
WINDOW = 64
LOCAL = 4


def field_table(codes, lengths):
    n = len(codes)
    kind = np.zeros(n, dtype=np.int64)
    cho = np.zeros(n, dtype=np.int64)
    jung = np.zeros(n, dtype=np.int64)
    jong = np.zeros(n, dtype=np.int64)
    for index in range(n):
        kind[index], cho[index], jung[index], jong[index] = parse_fields(
            codes[index], int(lengths[index])
        )
    return kind, cho, jung, jong


def scan_point(val, i, cho, jung, kind):
    target = int(val[i])
    start = max(0, i - WINDOW)
    local_start = max(0, i - LOCAL)
    window = val[start:i]
    if len(window) == 0:
        return None
    exact = window == target
    exact_any = bool(np.any(exact))
    exact_local = bool(np.any(val[local_start:i] == target)) if i > local_start else False
    exact_far = bool(np.any(val[start:local_start] == target)) if local_start > start else False
    dist = None
    if exact_any:
        hits = np.flatnonzero(exact)
        dist = int(len(window) - hits[-1])
    t_kind = int(kind[target])
    t_cho = int(cho[target])
    t_jung = int(jung[target])
    w_ids = window.astype(np.int64, copy=False)
    w_kind = kind[w_ids]
    w_cho = cho[w_ids]
    w_jung = jung[w_ids]
    hangul = (t_kind == 1) and (w_kind == 1)
    cho_echo = bool(np.any(hangul & (w_cho == t_cho))) if t_kind == 1 else False
    cj_echo = bool(np.any(hangul & (w_cho == t_cho) & (w_jung == t_jung))) if t_kind == 1 else False
    cho_echo_far = False
    cj_echo_far = False
    if t_kind == 1 and local_start > start:
        far_ids = val[start:local_start].astype(np.int64, copy=False)
        far_hangul = (kind[far_ids] == 1)
        cho_echo_far = bool(np.any(far_hangul & (cho[far_ids] == t_cho)))
        cj_echo_far = bool(
            np.any(far_hangul & (cho[far_ids] == t_cho) & (jung[far_ids] == t_jung))
        )
    return {
        "exact": exact_any,
        "exact_local": exact_local,
        "exact_far": exact_far and not exact_local,
        "copy_dist": dist,
        "cho_echo": cho_echo,
        "cj_echo": cj_echo,
        "cho_echo_far": cho_echo_far and not exact_local,
        "cj_echo_far": cj_echo_far and not exact_local,
        "hangul_target": t_kind == 1,
        "unique_window": int(len(np.unique(w_ids))),
    }


def pack_rows(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    def rate(name):
        return float(sum(1 for row in rows if row[name]) / n)

    dists = [row["copy_dist"] for row in rows if row["copy_dist"] is not None]
    hangul = [row for row in rows if row["hangul_target"]]
    return {
        "n": n,
        "exact": rate("exact"),
        "exact_local": rate("exact_local"),
        "exact_far_only": rate("exact_far"),
        "mean_copy_dist": float(sum(dists) / len(dists)) if dists else None,
        "cho_echo": rate("cho_echo"),
        "cj_echo": rate("cj_echo"),
        "cho_echo_far": rate("cho_echo_far"),
        "cj_echo_far": rate("cj_echo_far"),
        "hangul_n": len(hangul),
        "cho_echo_hangul": float(sum(1 for row in hangul if row["cho_echo"]) / len(hangul)) if hangul else 0.0,
        "cj_echo_hangul": float(sum(1 for row in hangul if row["cj_echo"]) / len(hangul)) if hangul else 0.0,
        "mean_unique_window": float(sum(row["unique_window"] for row in rows) / n),
    }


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
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    true_fields = field_table(true_codes, true_lengths)
    freq = np.bincount(payload["train"].astype(np.int64, copy=False)[:10_000_000], minlength=len(chars)).astype(np.int64)
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, freq, 40_164_010, True,
    )
    shuf_fields = field_table(shuf_codes, shuf_lengths)
    buckets = {
        "true": {"all": [], "w1": [], "w2": [], "w3": [], "w4": [], "mid": []},
        "shuf": {"all": [], "w1": [], "w2": [], "w3": [], "w4": [], "mid": []},
    }
    for pos in selected.tolist():
        i = int(pos)
        wi = word_index(val, space_mask, i)
        names = ["all"]
        if wi == 1:
            names.append("w1")
        else:
            names.append("mid")
            if wi == 2:
                names.append("w2")
            elif wi == 3:
                names.append("w3")
            else:
                names.append("w4")
        for arm, fields in (("true", true_fields), ("shuf", shuf_fields)):
            row = scan_point(val, i, fields[1], fields[2], fields[0])
            if row is None:
                continue
            for name in names:
                buckets[arm][name].append(row)
    result = {
        "schema": "GLIM4_01_WINDOW64_ECHO_V1",
        "verdict": "ORACLE_WINDOW64_ECHO",
        "config": {
            "window": WINDOW,
            "local": LOCAL,
            "n_points": int(len(selected)),
            "cache": str(args.cache),
        },
        "true": {name: pack_rows(rows) for name, rows in buckets["true"].items()},
        "shuf": {name: pack_rows(rows) for name, rows in buckets["shuf"].items()},
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name in ("all", "w1", "w2", "w3", "w4"):
        t = result["true"][name]
        s = result["shuf"][name]
        print(
            f"[ECHO] {name} n={t['n']} exact={t['exact']:.3f} "
            f"local={t['exact_local']:.3f} far={t['exact_far_only']:.3f} "
            f"cj={t['cj_echo']:.3f} cj_shuf={s['cj_echo']:.3f} "
            f"cho={t['cho_echo']:.3f} cho_shuf={s['cho_echo']:.3f}",
            flush=True,
        )
    print("[VERDICT] ORACLE_WINDOW64_ECHO", flush=True)


if __name__ == "__main__":
    main()
