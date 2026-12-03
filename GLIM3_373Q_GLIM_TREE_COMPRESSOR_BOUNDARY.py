#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 373Q: 같은 접미계수에서 GLIM 부호나무의 고유 BPC 기여만 판별한다."""

from __future__ import annotations

import argparse
import collections
import hashlib
import importlib.util
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np

try:
    import psutil
except ImportError:  # 코랩 최소환경에서는 RSS를 미측정으로 남긴다.
    psutil = None


코드버전 = "GLIM3_373Q_GLIM_TREE_COMPRESSOR_BOUNDARY_V1"
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본출력 = Path("_glim3_373q_local/glim3_373q_glim_tree_compressor_boundary_results.json")
최대바이트 = 20_000_000
질의수 = 512
최대깊이 = 4
시한초 = 600.0
알파벳크기 = 11_172


def 모듈읽기(path: Path):
    spec = importlib.util.spec_from_file_location("glim3_322_for_373q", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("정식 GLIM 부호기를 읽지 못함")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def 완전행(path: Path, limit: int):
    used = 0
    with path.open("rb") as f:
        while used < limit:
            raw = f.readline()
            if not raw or used + len(raw) > limit:
                break
            used += len(raw)
            yield raw


def 한글구간(text: str):
    run = []
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3:
            run.append(o - 0xAC00)
        elif run:
            yield run
            run = []
    if run:
        yield run


def 문서들(path: Path, limit: int):
    seen = set()
    for raw in 완전행(path, limit):
        digest = hashlib.sha256(raw.rstrip(b"\r\n")).digest()
        if digest in seen:
            continue
        seen.add(digest)
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            continue
        yield digest, list(한글구간(text))


def 시험질의(path: Path, limit: int, n: int):
    rows = []
    train_docs = test_docs = 0
    for digest, runs in 문서들(path, limit):
        fold = int.from_bytes(digest[:8], "big") % 100
        if fold < 90:
            train_docs += 1
            continue
        test_docs += 1
        candidates = []
        for ri, run in enumerate(runs):
            for pos in range(4, len(run)):
                key = hashlib.sha256(b"373Q|" + digest + f"|{ri}|{pos}".encode("ascii")).digest()
                candidates.append((key, tuple(run[pos-4:pos]), run[pos]))
        if candidates:
            key, ctx, target = min(candidates, key=lambda x: x[0])
            rows.append((key, digest.hex(), ctx, target))
    rows.sort(key=lambda x: x[0])
    rows = rows[:n]
    if len(rows) < min(256, n):
        raise RuntimeError(f"시험 질의 부족: {len(rows)}")
    return rows, train_docs, test_docs


def 필요한문맥(rows):
    wanted = {d: set() for d in range(1, 최대깊이 + 1)}
    for _key, _doc, ctx4, _target in rows:
        for d in range(1, 최대깊이 + 1):
            wanted[d].add(tuple(ctx4[-d:]))
    return wanted


def 잘라계수(path: Path, limit: int, wanted):
    counts = {0: {(): collections.Counter()}}
    for d in range(1, 최대깊이 + 1):
        counts[d] = {c: collections.Counter() for c in wanted[d]}
    transitions = 0
    for digest, runs in 문서들(path, limit):
        if int.from_bytes(digest[:8], "big") % 100 >= 90:
            continue
        for run in runs:
            for i, y in enumerate(run):
                counts[0][()][y] += 1
                transitions += 1
                for d in range(1, 최대깊이 + 1):
                    if i < d:
                        break
                    c = tuple(run[i-d:i])
                    bucket = counts[d].get(c)
                    if bucket is not None:
                        bucket[y] += 1
    return counts, transitions


def 전역대조(path: Path, limit: int, wanted):
    """작은 실제 접두에서 lazy와 독립 전역계수가 같은지 검사한다."""
    lazy, _ = 잘라계수(path, limit, wanted)
    full = {d: collections.defaultdict(collections.Counter) for d in range(최대깊이 + 1)}
    for digest, runs in 문서들(path, limit):
        if int.from_bytes(digest[:8], "big") % 100 >= 90:
            continue
        for run in runs:
            for i, y in enumerate(run):
                full[0][()][y] += 1
                for d in range(1, 최대깊이 + 1):
                    if i < d:
                        break
                    full[d][tuple(run[i-d:i])][y] += 1
    mismatches = 0
    checked = 0
    for d in range(최대깊이 + 1):
        for c, got in lazy[d].items():
            checked += 1
            if got != full[d].get(c, collections.Counter()):
                mismatches += 1
    return checked, mismatches


def patricia_paths(codes):
    items = sorted((code, sym) for sym, code in enumerate(codes))
    if len({x[0] for x in items}) != len(items):
        raise RuntimeError("부호 충돌")
    out = [None] * len(items)

    def rec(part, start, decisions):
        if len(part) == 1:
            out[part[0][1]] = decisions or "0"
            return
        pos = start
        width = len(part[0][0])
        while pos < width and all(x[0][pos] == part[0][0][pos] for x in part[1:]):
            pos += 1
        if pos >= width:
            raise RuntimeError("Patricia 분기 실패")
        left = [x for x in part if x[0][pos] == "0"]
        right = [x for x in part if x[0][pos] == "1"]
        if not left or not right:
            raise RuntimeError("빈 Patricia 가지")
        rec(left, pos + 1, decisions + "0")
        rec(right, pos + 1, decisions + "1")

    rec(items, 0, "")
    return out


def 빈도균형_paths(weights):
    order = sorted(range(len(weights)), key=lambda s: (-weights[s], s))
    out = [None] * len(order)

    def rec(part, prefix):
        if len(part) == 1:
            out[part[0]] = prefix or "0"
            return
        vals = [weights[s] + 1 for s in part]
        total = sum(vals)
        acc = 0
        best_i, best_gap = 1, float("inf")
        for i in range(1, len(part)):
            acc += vals[i-1]
            gap = abs(total - 2 * acc)
            if gap < best_gap:
                best_i, best_gap = i, gap
        rec(part[:best_i], prefix + "0")
        rec(part[best_i:], prefix + "1")

    rec(order, "")
    return out


def 나무감사(paths):
    if len(paths) != 알파벳크기 or any(p is None for p in paths):
        raise RuntimeError("잎 수 불일치")
    if len(set(paths)) != 알파벳크기:
        raise RuntimeError("잎 경로 충돌")
    leaves = {p: s for s, p in enumerate(paths)}
    prefix_bad = 0
    prefixes = set()
    for p in paths:
        for i in range(1, len(p)):
            prefixes.add(p[:i])
    for p in paths:
        prefix_bad += int(p in prefixes)
    roundtrip = sum(leaves[p] != s for s, p in enumerate(paths))
    return {"leaves": len(leaves), "prefix_errors": prefix_bad,
            "roundtrip_errors": roundtrip,
            "mean_decisions": float(np.mean([len(p) for p in paths])),
            "max_decisions": max(map(len, paths))}


def 무작위소유(paths, seed):
    rng = random.Random(seed)
    shuffled = list(paths)
    rng.shuffle(shuffled)
    return shuffled


class 나무확률:
    def __init__(self, paths):
        self.paths = paths
        self.cache = {}

    def logp(self, depth, context, counter, target):
        key = (depth, context)
        stats = self.cache.get(key)
        if stats is None:
            stats = collections.defaultdict(lambda: [0, 0])
            for sym, count in counter.items():
                path = self.paths[sym]
                prefix = ""
                for bit in path:
                    stats[prefix][bit == "1"] += count
                    prefix += bit
            self.cache[key] = stats
        value = 0.0
        prefix = ""
        for bit in self.paths[target]:
            n0, n1 = stats.get(prefix, (0, 0))
            nb = n1 if bit == "1" else n0
            value += math.log2((2 * nb + 1) / (2 * (n0 + n1) + 2))
            prefix += bit
        return value


def 혼합확률(model, counts, ctx4, target):
    logs = []
    Ns, Ts = [], []
    for d in range(최대깊이 + 1):
        c = () if d == 0 else tuple(ctx4[-d:])
        bucket = counts[d].get(c, collections.Counter())
        logs.append(model.logp(d, c, bucket, target))
        Ns.append(sum(bucket.values()))
        Ts.append(len(bucket))
    p = 2.0 ** logs[0]
    for d in range(1, 최대깊이 + 1):
        if Ns[d] > 0:
            p = (Ns[d] * (2.0 ** logs[d]) + Ts[d] * p) / (Ns[d] + Ts[d])
    return max(p, np.finfo(np.float64).tiny), Ns


def bootstrap_ci(delta, seed=373301, rounds=4000):
    rng = np.random.default_rng(seed)
    n = len(delta)
    means = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        means[i] = np.mean(delta[rng.integers(0, n, n)])
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def run(args):
    started = time.perf_counter()
    workspace = Path(args.workspace).resolve()
    corpus = Path(args.corpus).resolve()
    source322 = workspace / "GLIM3_322A_1G대2G_코랩복붙용_풀코드.py"
    m322 = 모듈읽기(source322)
    encoder = m322.glim

    codes = []
    decode_errors = 0
    for i in range(알파벳크기):
        ch = chr(0xAC00 + i)
        bits = encoder.encode_syllable(ch)
        codes.append(bits)
        decode_errors += int(bits is None or len(bits) != 58 or encoder.decode_syllable(bits) != ch)
    if decode_errors or len(set(codes)) != 알파벳크기:
        raise RuntimeError(f"정식 GLIM 왕복/충돌 오류: {decode_errors}")

    rows, train_docs, test_docs = 시험질의(corpus, args.bytes, args.queries)
    wanted = 필요한문맥(rows)
    small_wanted = {d: set(list(wanted[d])[:16]) for d in wanted}
    checked, mismatches = 전역대조(corpus, min(args.bytes, 200_000), small_wanted)
    if mismatches:
        raise RuntimeError(f"lazy 계수 등가 실패: {mismatches}/{checked}")
    counts, transitions = 잘라계수(corpus, args.bytes, wanted)

    global_counts = counts[0][()]
    weights = [global_counts.get(i, 0) for i in range(알파벳크기)]
    glim_paths = patricia_paths(codes)
    opaque_paths = patricia_paths([format(i, "014b") for i in range(알파벳크기)])
    trees = {
        "glim": glim_paths,
        "frequency_balanced": 빈도균형_paths(weights),
        "opaque_id": opaque_paths,
        "random_373201": 무작위소유(glim_paths, 373201),
        "random_373202": 무작위소유(glim_paths, 373202),
        "random_373203": 무작위소유(glim_paths, 373203),
    }
    audits = {name: 나무감사(paths) for name, paths in trees.items()}
    if any(a["prefix_errors"] or a["roundtrip_errors"] for a in audits.values()):
        raise RuntimeError("부호나무 감사 실패")

    losses = {name: [] for name in trees}
    supported2 = 0
    for name, paths in trees.items():
        model = 나무확률(paths)
        for _key, _doc, ctx4, target in rows:
            p, Ns = 혼합확률(model, counts, ctx4, target)
            losses[name].append(-math.log2(p))
            if name == "glim":
                supported2 += int(any(Ns[d] > 0 for d in range(2, 최대깊이 + 1)))

    means = {k: float(np.mean(v)) for k, v in losses.items()}
    controls = [k for k in means if k != "glim"]
    strongest = min(controls, key=lambda k: means[k])
    delta = np.asarray(losses["glim"]) - np.asarray(losses[strongest])
    ci = bootstrap_ci(delta)
    gain = means[strongest] - means["glim"]
    elapsed = time.perf_counter() - started
    win = (all(means["glim"] < means[k] for k in controls)
           and gain >= 0.01 and ci[1] < 0.0
           and decode_errors == 0 and elapsed <= 시한초)
    verdict = "GLIM3_373Q_GLIM_TREE_SPECIFIC_SIGNAL" if win else "GLIM3_373Q_COMPRESSOR_ONLY_STOP"

    result = {
        "code_version": 코드버전,
        "verdict": verdict,
        "claim_boundary": "음절 접미통계 BPC의 부호나무 기여만 측정; 의미 일반화 주장이 아님",
        "input": {"corpus": str(corpus), "bytes": args.bytes,
                  "train_documents": train_docs, "test_documents": test_docs,
                  "queries": len(rows), "training_transitions": transitions},
        "contracts": {"glim_valid_frames": 알파벳크기,
                      "glim_roundtrip_errors": decode_errors,
                      "lazy_global_contexts_checked": checked,
                      "lazy_global_mismatches": mismatches,
                      "test_document_duplicates": len(rows) - len({r[1] for r in rows})},
        "activation": {"direct_activation_percent": 100.0,
                       "depth2plus_reuse_percent": 100.0 * supported2 / len(rows),
                       "requested_context_nodes": {str(d): len(counts[d]) for d in counts},
                       "nonempty_context_nodes": {str(d): sum(bool(c) for c in counts[d].values()) for d in counts}},
        "tree_audits": audits,
        "bpc_bits_per_syllable": means,
        "strongest_general_control": strongest,
        "glim_gain_over_strongest": gain,
        "paired_glim_minus_control_mean": float(np.mean(delta)),
        "paired_glim_minus_control_bootstrap95": ci,
        "elapsed_seconds": elapsed,
        "throughput_training_transitions_per_second": transitions / max(elapsed, 1e-9),
        "rss_bytes_at_verdict": (int(psutil.Process(os.getpid()).memory_info().rss)
                                  if psutil is not None else None),
        "official_scores_before": {"학습": 58, "추론": 66, "출력": 30},
        "official_score_change": {"학습": 0, "추론": 0, "출력": 0},
    }
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[BPC] " + json.dumps(means, ensure_ascii=False), flush=True)
    print(f"[VERDICT] verdict={verdict} strongest={strongest} gain={gain:.6f} "
          f"ci95={ci} elapsed={elapsed:.3f}", flush=True)
    print(f"[RESULTS] path={out.resolve()}", flush=True)
    return 0 if win else 2


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", default=str(Path(__file__).resolve().parent))
    p.add_argument("--corpus", default=str(기본말뭉치))
    p.add_argument("--bytes", type=int, default=최대바이트)
    p.add_argument("--queries", type=int, default=질의수)
    p.add_argument("--output", default=str(기본출력))
    args = p.parse_args()
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
