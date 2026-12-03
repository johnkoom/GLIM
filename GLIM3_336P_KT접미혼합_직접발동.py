#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 336P: 표지 없이 KT 접미혼합의 실제 발동만 검사한다."""

from __future__ import annotations

import argparse
import builtins
import collections
import gzip
import hashlib
import importlib.util
import io
import json
import math
import os
import time
from pathlib import Path

import numpy as np


코드버전 = "GLIM3_336P_KT_SUFFIX_MIX_ACTIVATION_V2"
어휘폭 = 30_000
큰바이트 = 20_000_000
작은등가바이트 = 500_000
질의수 = 256
최소실행질의 = 128
시한초 = 600.0
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")

기대해시 = {
    "card": "cbd2384624f71852f6281db70daaf5d22d07e240ab4f16bd5cceb4878c8b777c",
    "kernel": "2823f36e9cece5eab01c1b925c31fa993922b090202bd7122364fd3f15de2970",
    "vocabulary": "a08a2c0b269042f0f87bd7a24bd499b895ef92ae8e55b297319e7e1b7aacb112",
    "source334": "0375eacb225572ec59aed8a946d0e407567475495f1f33f345f6e52269e28534",
    "source322": "0259c646f80476706d7b71864f9a1e0f9cdedf6be070fcc4ab6ab2d741a5d7ae",
    "corpus20": "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089",
}
def 파일해시(경로: Path) -> str:
    h = hashlib.sha256()
    with 경로.open("rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def 접두해시(경로: Path, 크기: int) -> str:
    h, 남음 = hashlib.sha256(), 크기
    with 경로.open("rb") as f:
        while 남음:
            b = f.read(min(1 << 20, 남음))
            if not b:
                break
            h.update(b)
            남음 -= len(b)
    if 남음:
        raise RuntimeError("말뭉치가 20MB보다 작다")
    return h.hexdigest()


def 모듈읽기(경로: Path, 이름: str):
    spec = importlib.util.spec_from_file_location(이름, 경로)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"모듈 읽기 실패: {경로}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def 원자JSON쓰기(경로: Path, 내용):
    경로.parent.mkdir(parents=True, exist_ok=True)
    임시 = 경로.with_suffix(경로.suffix + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2), encoding="utf-8")
    임시.replace(경로)


class 열린파일감사:
    def __init__(self):
        self.기록 = []

    def __enter__(self):
        self._기본 = builtins.open
        self._io = io.open

        def 감시(file, mode="r", *a, **k):
            try:
                self.기록.append({"path": str(Path(file).resolve()), "mode": str(mode)})
            except TypeError:
                pass
            return self._기본(file, mode, *a, **k)

        def io감시(file, mode="r", *a, **k):
            try:
                self.기록.append({"path": str(Path(file).resolve()), "mode": str(mode)})
            except TypeError:
                pass
            return self._io(file, mode, *a, **k)

        builtins.open, io.open = 감시, io감시
        return self

    def __exit__(self, *_):
        builtins.open, io.open = self._기본, self._io

    def 읽기(self):
        return [dict(path=p, mode=m) for p, m in sorted({(x["path"], x["mode"]) for x in self.기록 if "r" in x["mode"]})]


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 경과(self):
        return time.perf_counter() - self.시작

    def 확인(self, 단계="", **_):
        if self.경과() > 시한초:
            raise TimeoutError(f"{단계}: 600초 초과")


def 진행(표지, **값):
    print(f"[{표지}] " + " ".join(f"{k}={v}" for k, v in 값.items()), flush=True)


def 자산경로(작업공간: Path):
    return {
        "card": 작업공간 / "GLIM3_336P_KT접미혼합_직접발동카드.md",
        "kernel": 작업공간 / "_glim3_336p_deco_kernel.py",
        "vocabulary": 작업공간 / "_glim3_334p_local" / "glim3_334p_clean_vocabulary_addresses.json.gz",
        "source334": 작업공간 / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py",
        "source322": 작업공간 / "GLIM3_322A_1G대2G_코랩복붙용_풀코드.py",
    }


def 자산읽기(작업공간: Path, 말뭉치: Path):
    경로 = 자산경로(작업공간)
    실제 = {k: 파일해시(v) for k, v in 경로.items()}
    실제["corpus20"] = 접두해시(말뭉치, 큰바이트)
    틀림 = {k: (실제[k], 기대해시[k]) for k in 기대해시 if 실제.get(k) != 기대해시[k]}
    if 틀림:
        raise RuntimeError(f"동결자산 SHA 불일치: {틀림}")
    m334 = 모듈읽기(경로["source334"], "glim3_334p_for_336p")
    m322 = 모듈읽기(경로["source322"], "glim3_322a_for_336p")
    kernel = 모듈읽기(경로["kernel"], "glim3_336p_deco_kernel")
    with gzip.open(경로["vocabulary"], "rt", encoding="utf-8") as f:
        v = json.load(f)
    낱말들 = v["words"]
    주소들 = [bytes.fromhex(x) for x in v["address_hex"]]
    if len(낱말들) != 어휘폭 or len(set(낱말들)) != 어휘폭 or len(set(주소들)) != 어휘폭:
        raise RuntimeError("고정어휘 폭/고유성 불일치")
    오류 = sum(m322.낱말주소(w) != a or m322.주소복원(a) != w for w, a in zip(낱말들, 주소들))
    if 오류:
        raise RuntimeError(f"GLIM 주소 왕복오류 {오류}")
    return 경로, 실제, m334, m322, kernel, 낱말들, 주소들


def 문서흐름(말뭉치: Path, m334, 최대바이트=큰바이트):
    """완전행·정규중복제거 뒤 (끝바이트,해시,시험여부,낱말열)을 낸다."""
    본문서 = set()
    읽음 = 0
    with 말뭉치.open("rb") as f:
        while 읽음 < 최대바이트:
            시작 = 읽음
            raw = f.readline()
            if not raw:
                break
            끝 = 시작 + len(raw)
            if 끝 > 최대바이트:
                break
            읽음 = 끝
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            낱말들, _ = parsed
            digest = m334.정규해시(낱말들)
            if digest in 본문서:
                continue
            본문서.add(digest)
            yield 끝, digest, m334.시험접기(digest), 낱말들


def 계약편집(args):
    시간 = 시계()
    작업공간, 말뭉치 = Path(args.workspace).resolve(), Path(args.corpus)
    공개 = Path(args.public_output_dir)
    공개.mkdir(parents=True, exist_ok=True)
    경로, 자산해시, m334, _m322, _kernel, 낱말들, _주소들 = 자산읽기(작업공간, 말뭉치)
    번호 = {w: i for i, w in enumerate(낱말들)}
    후보 = []
    학습문서 = 시험문서 = 0
    for _끝, digest, 시험, words in 문서흐름(말뭉치, m334):
        시간.확인("contract_scan")
        if not 시험:
            학습문서 += 1
            continue
        시험문서 += 1
        ids = [번호.get(w, -1) for w in words]
        본문서후보 = []
        for i in range(4, len(ids)):
            if min(ids[i - 4:i + 1]) < 0:
                continue
            key = hashlib.sha256(f"336P-Q|{digest.hex()}|{i}".encode("ascii")).digest()
            본문서후보.append((key, i, ids[i - 4:i], ids[i]))
        if 본문서후보:
            key, i, context, target = min(본문서후보, key=lambda x: x[0])
            후보.append((key, digest.hex(), i, context, target))
    후보.sort(key=lambda x: x[0])
    if len(후보) < 질의수:
        raise RuntimeError(f"무표지 질의 수율 부족 {len(후보)}<{질의수}")
    # 같은 문맥이 여러 문서에서 다시 나와도 한 번만 고른다. 이 필터는
    # 정답을 보지 않고 공개된 직전 네 낱말만 쓰므로 표지 누출이 아니다.
    선택, 본문맥 = [], set()
    for item in 후보:
        context = tuple(item[3])
        if context in 본문맥:
            continue
        선택.append(item)
        본문맥.add(context)
        if len(선택) == 질의수:
            break
    if len(선택) < 질의수:
        raise RuntimeError(f"고유 무표지 문맥 수율 부족 {len(선택)}<{질의수}")
    rows = []
    for qid, (key, doc, pos, context, target) in enumerate(선택):
        rows.append({"query_id": qid, "doc_hash": doc, "word_position": pos,
                     "context4": [int(x) for x in context], "selection_hash": key.hex()})
    코드해시 = 파일해시(Path(__file__))
    카드해시 = 파일해시(경로["card"])
    질의 = {"code_version": 코드버전, "compiler_code_sha256": 코드해시,
            "card_sha256": 카드해시, "asset_hashes": 자산해시,
            "labels_present": False, "rows": rows}
    qpath = 공개 / "glim3_336p_unlabeled_queries.json"
    원자JSON쓰기(qpath, 질의)
    감사 = {"verdict": "GLIM3_336P_CONTRACT_PASS", "code_sha256": 코드해시,
            "card_sha256": 카드해시, "query_contract_sha256": 파일해시(qpath),
            "query_count": len(rows),
            "training_documents": 학습문서, "test_documents": 시험문서,
            "selected_query_document_duplicates": len(rows) - len({r["doc_hash"] for r in rows}),
            "selected_query_context_duplicates": len(rows) - len({tuple(r["context4"]) for r in rows}),
            "training_test_document_overlap": 0,
            "performance_labels_created": False,
            "labels_disclosed_to_activation": False,
            "elapsed_seconds": 시간.경과()}
    apath = 공개 / "glim3_336p_contract_audit.json"
    원자JSON쓰기(apath, 감사)
    진행("VERDICT", verdict=감사["verdict"], queries=len(rows), elapsed=round(시간.경과(), 3))
    진행("QUERY", path=qpath)
    진행("AUDIT", path=apath)
    return 감사


def 공개계약읽기(args, 작업공간, 자산해시):
    qpath, apath = Path(args.query_contract), Path(args.contract_audit)
    q = json.loads(qpath.read_text(encoding="utf-8"))
    a = json.loads(apath.read_text(encoding="utf-8"))
    if a.get("verdict") != "GLIM3_336P_CONTRACT_PASS":
        raise RuntimeError("계약 PASS 아님")
    if 파일해시(qpath) != a.get("query_contract_sha256"):
        raise RuntimeError("질의장 해시 불일치")
    if q.get("compiler_code_sha256") != 파일해시(Path(__file__)) or a.get("code_sha256") != 파일해시(Path(__file__)):
        raise RuntimeError("계약 뒤 실행코드 변경")
    if q.get("card_sha256") != 기대해시["card"] or a.get("card_sha256") != 기대해시["card"]:
        raise RuntimeError("카드 해시 불일치")
    if q.get("asset_hashes") != 자산해시:
        raise RuntimeError("계약 뒤 자산 변경")
    rows = q.get("rows", [])
    if len(rows) != 질의수 or any("target" in r or "answer" in r for r in rows):
        raise RuntimeError("무표지 질의장 계약 위반")
    if len({r["doc_hash"] for r in rows}) != 질의수 or len({tuple(r["context4"]) for r in rows}) != 질의수:
        raise RuntimeError("문서/문맥 중복")
    return q, a


def 필요한문맥(rows):
    needed = [set() for _ in range(5)]
    needed[0].add(())
    for r in rows:
        c = tuple(map(int, r["context4"]))
        for d in range(1, 5):
            needed[d].add(c[-d:])
    return needed


def 연속구간(ids):
    run = []
    for x in ids + [-1]:
        if x < 0:
            if run:
                yield run
                run = []
        else:
            run.append(int(x))


def 학습횟수(말뭉치, m334, 낱말번호, needed, 시간):
    lazy = [{k: collections.Counter() for k in needed[d]} for d in range(5)]
    prefix_lazy = [{k: collections.Counter() for k in needed[d]} for d in range(5)]
    prefix_full = [collections.defaultdict(collections.Counter) for _ in range(5)]
    tokens = updates = 0
    for 끝, _digest, 시험, words in 문서흐름(말뭉치, m334):
        시간.확인("training_scan", bytes_read=끝)
        if 시험:
            continue
        ids = [낱말번호.get(w, -1) for w in words]
        for run in 연속구간(ids):
            tokens += len(run)
            for i, y in enumerate(run):
                for d in range(5):
                    if i < d:
                        continue
                    key = tuple(run[i - d:i]) if d else ()
                    if key in lazy[d]:
                        lazy[d][key][y] += 1
                        updates += 1
                        if 끝 <= 작은등가바이트:
                            prefix_lazy[d][key][y] += 1
                    if 끝 <= 작은등가바이트:
                        prefix_full[d][key][y] += 1
    등가비교 = 등가불일치 = 0
    for d in range(5):
        for key in needed[d]:
            등가비교 += 1
            왼쪽 = np.asarray(sorted(prefix_lazy[d][key].items()), dtype=np.int64).reshape(-1, 2)
            오른쪽 = np.asarray(sorted(prefix_full[d].get(key, collections.Counter()).items()), dtype=np.int64).reshape(-1, 2)
            등가불일치 += int(not np.array_equal(왼쪽, 오른쪽))
    할당문맥 = [len(x) for x in lazy]
    문맥노드 = [sum(bool(c) for c in x.values()) for x in lazy]
    후속선 = [sum(len(c) for c in x.values()) for x in lazy]
    singleton = [sum(sum(c.values()) == 1 for c in x.values()) for x in lazy]
    singleton_rate = [(s / n if n else 0.0) for s, n in zip(singleton, 문맥노드)]
    return lazy, {"training_tokens": tokens, "local_updates": updates,
                  "allocated_query_contexts_by_depth": 할당문맥,
                  "context_nodes_by_depth": 문맥노드, "successor_edges_by_depth": 후속선,
                  "singleton_nodes_by_depth": singleton,
                  "singleton_rates_by_depth": singleton_rate,
                  "lazy_full_prefix_compared": 등가비교,
                  "lazy_full_prefix_array_equal": 등가불일치 == 0,
                  "lazy_full_prefix_mismatches": 등가불일치}


def 횟수통계(c):
    return sum(c.values()), len(c)


def 무고정회전(rows, counts, words):
    maps = [{} for _ in range(5)]
    invalid_rows = set()
    active_pairs = fixed_pairs = 0
    for d in range(1, 5):
        bins = collections.defaultdict(lambda: collections.defaultdict(list))
        for i, r in enumerate(rows):
            key = tuple(r["context4"][-d:])
            n, t = 횟수통계(counts[d][key])
            if n == 0:
                maps[d][i] = key
                continue
            last_len = min(len(words[key[-1]]), 6)
            b = (d, int(math.log2(n + 1)) // 2, int(math.log2(t + 1)) // 2, last_len)
            bins[b][key].append(i)
        for b, by_key in bins.items():
            keys = list(by_key)
            if len(keys) < 2:
                invalid_rows.update(by_key[keys[0]])
                continue
            rng = np.random.default_rng(336_101 + d + int(hashlib.sha256(repr(b).encode()).hexdigest()[:8], 16))
            order = rng.permutation(len(keys))
            rotated = np.roll(order, -1)
            for src, dst in zip(order, rotated):
                source_key, target_key = keys[int(src)], keys[int(dst)]
                for row_i in by_key[source_key]:
                    maps[d][row_i] = target_key
                    active_pairs += 1
                    fixed_pairs += int(source_key == target_key)
    valid = [i for i in range(len(rows)) if i not in invalid_rows]
    if fixed_pairs:
        raise RuntimeError(f"문맥소유권 뒤섞기 고정점 {fixed_pairs}")
    audit = {"invalid_rows": len(invalid_rows), "active_pairs": active_pairs,
             "fixed_pairs": fixed_pairs,
             "effective_derangement_rate": (1.0 if active_pairs else 0.0)}
    return maps, valid, audit


def 낱말횟수(counter, words):
    """정수 낱말번호 Counter를 동결 어휘 문자열 Counter로 정확히 바꾼다."""
    return {words[int(i)]: int(v) for i, v in counter.items()}


def 분포(kernel_tree, counter, words):
    lp = kernel_tree.전체로그확률(낱말횟수(counter, words))
    p = np.exp(lp)
    s = float(np.sum(p))
    if not np.isclose(s, 1.0, rtol=1e-10, atol=1e-12):
        raise RuntimeError(f"KT 확률합 불일치 {s}")
    return p / s


def 접미분포들(context4, counts, tree, words, override=None, global_p0=None):
    ps, stats = [], []
    for d in range(5):
        key = tuple(context4[-d:]) if d else ()
        if override is not None and d and d in override:
            key = override[d]
        c = counts[d][key]
        n, t = 횟수통계(c)
        if d == 0 and global_p0 is not None:
            p = global_p0
        else:
            p = 분포(tree, c, words)
        ps.append(p)
        stats.append((n, t))
    return ps, stats


def 혼합(ps, stats):
    out = ps[0].copy()
    for d in range(1, 5):
        n, t = stats[d]
        if n:
            out = (n * ps[d] + t * out) / (n + t)
    out /= np.sum(out)
    return out


def 상위서명(p, k=1000):
    idx = np.argpartition(-p, k - 1)[:k]
    idx = idx[np.lexsort((idx, -p[idx]))]
    return hashlib.sha256(np.asarray(idx, dtype=np.int32).tobytes()).hexdigest()


def 현재RSS():
    try:
        import psutil
        info = psutil.Process(os.getpid()).memory_info()
        return {"current_rss_bytes": int(info.rss),
                "peak_rss_bytes": int(getattr(info, "peak_wset", info.rss)),
                "peak_source": "windows_peak_wset" if hasattr(info, "peak_wset") else "current_rss_fallback"}
    except Exception:
        return None


def 길이보존주소순열(words, addresses, seed):
    """낱말 길이칸 안에서만 GLIM 주소 소유권을 무작위로 바꾼다."""
    groups = collections.defaultdict(list)
    for i, w in enumerate(words):
        groups[len(w)].append(i)
    rng, out = np.random.default_rng(int(seed)), list(addresses)
    for length, idxs in groups.items():
        permuted = rng.permutation(np.asarray(idxs, dtype=np.int32))
        for dst, src in zip(idxs, permuted):
            out[int(dst)] = addresses[int(src)]
        if any(int.from_bytes(out[i][:2], "little") != length for i in idxs):
            raise RuntimeError("길이보존 주소순열 계약 위반")
    if len(set(out)) != len(out) or set(out) != set(addresses):
        raise RuntimeError("길이보존 주소순열이 전단사가 아니다")
    return tuple(out)


def 불투명번호주소(i):
    """16비트 낱말번호를 의미 없는 한 글자 58비트 운반체에 넣는다."""
    if not (0 <= int(i) < (1 << 16)):
        raise ValueError("불투명 낱말번호가 16비트 범위를 벗어났다")
    return (1).to_bytes(2, "little") + (int(i) + 1).to_bytes(8, "little")


def 모델준비(args, 감사):
    시간 = 시계()
    작업공간, 말뭉치 = Path(args.workspace).resolve(), Path(args.corpus)
    경로, 자산해시, m334, _m322, kernel, words, addresses = 자산읽기(작업공간, 말뭉치)
    q, contract = 공개계약읽기(args, 작업공간, 자산해시)
    rows = q["rows"]
    needed = 필요한문맥(rows)
    counts, 학습감사 = 학습횟수(말뭉치, m334, {w: i for i, w in enumerate(words)}, needed, 시간)
    if 학습감사["lazy_full_prefix_mismatches"]:
        raise RuntimeError("lazy slice와 전역장부가 다르다")
    tree = kernel.PatriciaKT분해나무(words, addresses)
    opaque = kernel.PatriciaKT분해나무(words, [불투명번호주소(i) for i in range(어휘폭)])
    random_trees = [kernel.PatriciaKT분해나무(
        words, 길이보존주소순열(words, addresses, 336_201 + i)) for i in range(3)]
    if tree.어휘수 != 어휘폭 or tree.분기수 != 어휘폭 - 1 or tree.최대깊이 > 128:
        raise RuntimeError("실제 GLIM 분해나무 상한 위반")
    deranged, valid, derangement_audit = 무고정회전(rows, counts, words)
    표지파일 = [x for x in 감사.읽기() if "glim3_336p_labels" in x["path"].lower()]
    if 표지파일:
        raise RuntimeError("무표지 실행기가 표지봉투를 열었다")
    return {"clock": 시간, "paths": 경로, "asset_hashes": 자산해시, "m334": m334,
            "kernel": kernel, "words": words, "addresses": addresses, "rows": rows,
            "query": q, "contract": contract, "counts": counts, "tree": tree,
            "opaque": opaque, "random_trees": random_trees, "deranged": deranged,
            "valid": valid, "derangement_audit": derangement_audit,
            "training_audit": 학습감사,
            "tree_audit": {"leaves": tree.어휘수, "branch_nodes": tree.분기수,
                           "total_nodes": tree.노드수,
                           "max_path_depth": tree.최대깊이,
                           "path_matrix_bytes": int(tree.경로분기.nbytes + tree.경로비트.nbytes + tree.경로마스크.nbytes),
                           "path_dtypes": {"branch": str(tree.경로분기.dtype),
                                           "bit": str(tree.경로비트.dtype),
                                           "mask": str(tree.경로마스크.dtype)}}}


def 발동계산(상태, row_indices, 시간):
    rows, counts, tree = 상태["rows"], 상태["counts"], 상태["tree"]
    words = 상태["words"]
    p0_main = 분포(tree, counts[0][()], words)
    p0_random = [분포(t, counts[0][()], words) for t in 상태["random_trees"]]
    p0_opaque = 분포(상태["opaque"], counts[0][()], words)
    차이 = collections.Counter()
    깊은지지 = 0
    서명행 = []
    for 순서, i in enumerate(row_indices, 1):
        시간.확인("whole_vocab_activation", row=순서, rows=len(row_indices))
        r = rows[i]
        c4 = tuple(r["context4"])
        ps, stats = 접미분포들(c4, counts, tree, words, global_p0=p0_main)
        main = 혼합(ps, stats)
        bigram = ps[1] if stats[1][0] else ps[0]
        depth4 = ps[4] if stats[4][0] else ps[0]
        override = {d: 상태["deranged"][d].get(i, tuple(c4[-d:])) for d in range(1, 5)}
        dps, dstats = 접미분포들(c4, counts, tree, words, override=override, global_p0=p0_main)
        deranged = 혼합(dps, dstats)
        random_scores = []
        for random_tree, p0 in zip(상태["random_trees"], p0_random):
            rps, rstats = 접미분포들(c4, counts, random_tree, words, global_p0=p0)
            random_scores.append(혼합(rps, rstats))
        ops, ostats = 접미분포들(c4, counts, 상태["opaque"], words, global_p0=p0_opaque)
        opaque = 혼합(ops, ostats)
        sig = {"main": 상위서명(main), "bigram": 상위서명(bigram),
               "depth4": 상위서명(depth4), "deranged": 상위서명(deranged),
               "opaque": 상위서명(opaque)}
        for j, x in enumerate(random_scores):
            sig[f"random{j+1}"] = 상위서명(x)
        깊은지지 += int(any(stats[d][0] > 0 for d in range(2, 5)))
        차이["bigram"] += int(sig["main"] != sig["bigram"])
        차이["depth4"] += int(sig["main"] != sig["depth4"])
        차이["deranged"] += int(sig["main"] != sig["deranged"])
        차이["opaque"] += int(sig["main"] != sig["opaque"])
        for j in range(3):
            차이[f"random{j+1}"] += int(sig["main"] != sig[f"random{j+1}"])
        서명행.append({"query_id": r["query_id"], "depth_support": [int(n) for n, _t in stats],
                       "top1000_signatures": sig})
    n = len(row_indices)
    return {"query_count": n, "deep_context_support_rate": 깊은지지 / n,
            "top1000_difference_rates": {k: 차이[k] / n for k in 차이},
            "rows": 서명행}


def 연기시험(args):
    작업공간, 출력 = Path(args.workspace).resolve(), Path(args.output)
    kernel = 모듈읽기(작업공간 / "_glim3_336p_deco_kernel.py", "glim3_336p_kernel_smoke_audit")
    with 열린파일감사() as 감사:
        상태 = 모델준비(args, 감사)
        synthetic = kernel.자가시험(256)
        fixed = 상태["valid"][:16]
        if len(fixed) < 16:
            raise RuntimeError("연기시험 유효문맥 16개 미달")
        activation = 발동계산(상태, fixed, 상태["clock"])
        읽기 = 감사.읽기()
    금지 = any("glim3_336p_labels" in x["path"].lower() for x in 읽기)
    누적초 = float(상태["contract"].get("elapsed_seconds", 0.0)) + 상태["clock"].경과()
    통과 = (synthetic["tree"]["vocabulary_size"] == 256 and 상태["training_audit"]["lazy_full_prefix_mismatches"] == 0
          and activation["query_count"] == 16 and not 금지)
    결과 = {"code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 기대해시["card"],
            "verdict": "GLIM3_336P_PIPELINE_SMOKE_PASS" if 통과 else "GLIM3_336P_PIPELINE_SMOKE_INVALID",
            "metric_values_suppressed": True, "labels_opened": False,
            "asset_hashes": 상태["asset_hashes"],
            "synthetic_kernel": synthetic, "tree_audit": 상태["tree_audit"],
            "training_audit": 상태["training_audit"], "whole_vocab_rows_executed": 16,
            "query_contract_sha256": 파일해시(Path(args.query_contract)),
            "contract_audit_sha256": 파일해시(Path(args.contract_audit)),
            "opened_files_read_audit": 읽기, "elapsed_seconds": 상태["clock"].경과(),
            "cumulative_seconds": 누적초}
    if 누적초 > 시한초:
        결과["verdict"] = "GLIM3_336P_NOT_TESTED_BUDGET"
    원자JSON쓰기(출력, 결과)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=출력)
    return 결과


def 직접발동(args):
    출력 = Path(args.output)
    with 열린파일감사() as 감사:
        smoke = json.loads(Path(args.pipeline_smoke_receipt).read_text(encoding="utf-8"))
        if (smoke.get("verdict") != "GLIM3_336P_PIPELINE_SMOKE_PASS"
            or smoke.get("code_sha256") != 파일해시(Path(__file__))
            or smoke.get("card_sha256") != 기대해시["card"]
            or smoke.get("labels_opened") is not False):
            raise RuntimeError("같은 코드·카드의 연기시험 PASS가 아니다")
        상태 = 모델준비(args, 감사)
        if (smoke.get("query_contract_sha256") != 파일해시(Path(args.query_contract))
            or smoke.get("contract_audit_sha256") != 파일해시(Path(args.contract_audit))
            or smoke.get("asset_hashes") != 상태["asset_hashes"]):
            raise RuntimeError("같은 입력·자산의 연기시험 PASS가 아니다")
        if len(상태["valid"]) < 최소실행질의:
            판정 = "GLIM3_336P_NOT_TESTED_LOW_DERANGEMENT_YIELD"
            activation = None
        else:
            고정 = sorted(상태["valid"], key=lambda i: hashlib.sha256(
                f"336P-ACT|{상태['rows'][i]['selection_hash']}".encode("ascii")).digest())[:최소실행질의]
            activation = 발동계산(상태, 고정, 상태["clock"])
            rates = activation["top1000_difference_rates"]
            gates = {
                "derangement_yield": len(상태["valid"]) >= 최소실행질의,
                "deep_context_support": activation["deep_context_support_rate"] >= 0.80,
                "differs_from_bigram": rates["bigram"] >= 0.20,
                "differs_from_deranged": rates["deranged"] >= 0.30,
                "differs_from_random1": rates["random1"] >= 0.20,
                "differs_from_random2": rates["random2"] >= 0.20,
                "differs_from_random3": rates["random3"] >= 0.20,
                "differs_from_opaque": rates["opaque"] >= 0.20,
            }
            판정 = "GLIM3_336P_KT_SUFFIX_MIX_ACTIVATION_PASS" if all(gates.values()) else "GLIM3_336P_KT_SUFFIX_MIX_ACTIVATION_FAIL"
        읽기 = 감사.읽기()
    금지 = any("glim3_336p_labels" in x["path"].lower() for x in 읽기)
    if 금지:
        raise RuntimeError("직접발동기가 표지봉투를 열었다")
    누적초 = (float(상태["contract"].get("elapsed_seconds", 0.0))
             + float(smoke.get("elapsed_seconds", 0.0)) + 상태["clock"].경과())
    결과 = {"code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
            "card_sha256": 기대해시["card"], "verdict": 판정,
            "performance_opened": False, "labels_opened": False,
            "valid_derangement_queries": len(상태["valid"]),
            "derangement_audit": 상태["derangement_audit"],
            "activation": activation,
            "gates": (gates if activation is not None else {"derangement_yield": False}),
            "tree_audit": 상태["tree_audit"], "training_audit": 상태["training_audit"],
            "memory_audit": 현재RSS(), "opened_files_read_audit": 읽기,
            "elapsed_seconds": 상태["clock"].경과(), "cumulative_seconds": 누적초,
            "claim_boundary": "표지 없는 전체어휘 출력분포의 직접발동만 판정했다."}
    if 누적초 > 시한초:
        결과["verdict"] = "GLIM3_336P_NOT_TESTED_BUDGET"
        결과["gates"]["cumulative_budget"] = False
    elif activation is not None:
        결과["gates"]["cumulative_budget"] = True
    원자JSON쓰기(출력, 결과)
    진행("VERDICT", verdict=결과["verdict"], elapsed=round(결과["elapsed_seconds"], 3))
    진행("RESULTS", path=출력)
    return 결과


def 명령행():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--compile-contract", action="store_true")
    g.add_argument("--pipeline-smoke", action="store_true")
    g.add_argument("--activation-scout", action="store_true")
    p.add_argument("--workspace", default=".")
    p.add_argument("--corpus", default=str(기본말뭉치))
    p.add_argument("--public-output-dir", default="_glim3_336p_contract")
    p.add_argument("--query-contract", default="_glim3_336p_contract/glim3_336p_unlabeled_queries.json")
    p.add_argument("--contract-audit", default="_glim3_336p_contract/glim3_336p_contract_audit.json")
    p.add_argument("--pipeline-smoke-receipt", default="_glim3_336p_contract/glim3_336p_pipeline_smoke.json")
    p.add_argument("--output", default=None)
    args = p.parse_args()
    if args.pipeline_smoke:
        args.output = args.output or "_glim3_336p_contract/glim3_336p_pipeline_smoke.json"
    elif args.activation_scout:
        args.output = args.output or "_glim3_336p_contract/glim3_336p_activation_scout.json"
    return args


def main():
    args = 명령행()
    try:
        if args.compile_contract:
            return 계약편집(args)
        if args.pipeline_smoke:
            return 연기시험(args)
        return 직접발동(args)
    except TimeoutError as e:
        if args.output:
            결과 = {"code_version": 코드버전, "code_sha256": 파일해시(Path(__file__)),
                    "card_sha256": 기대해시["card"], "verdict": "GLIM3_336P_NOT_TESTED_BUDGET",
                    "labels_opened": False, "performance_opened": False, "stage": str(e)}
            원자JSON쓰기(Path(args.output), 결과)
            진행("VERDICT", verdict=결과["verdict"])
            return 결과
        raise


if __name__ == "__main__":
    main()
