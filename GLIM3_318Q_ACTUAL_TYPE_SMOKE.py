#!/usr/bin/env python3
"""GLIM3 318Q 실제 캐시·그래프·Q12확신·101복귀 끝단 연기시험."""

import collections
import json

import GLIM3_318Q_CCTC_CONFIDENCE_SPLIT_OUTPUT_LANE as g318


def main():
    g318.g312.external_contract.외부시작 = g318.g312.외부시작
    g318.g312.g307.외부캐시 = g318.g312.캐시
    train, test, split = g318.g312.g307.외부4천저메모리()
    vocabulary, _ids, frequency = g318.g312.g271.build_vocabulary(train)
    word_to_address = {word:g318.g312.g300.토큰주소(word) for word in vocabulary}
    addresses = [word_to_address[word] for word in vocabulary]
    word_id = {word:index for index,word in enumerate(addresses)}
    surface = dict(zip(addresses, vocabulary))
    freq = collections.Counter({word_to_address[word]:frequency[word] for word in vocabulary})
    train_rows = g318.g312.g300.주소자료(train, word_to_address)
    test_rows = g318.g312.g300.주소자료(test, word_to_address)
    graph = g318.g312.g271.build_graph(train_rows, word_id)
    seen = g318.g312.g300.직접쌍(test_rows, word_id)
    nearby = g318.g312.g300.주소가까이(addresses, vocabulary, freq)
    queries, audit = g318.g312.g306.시험질의만들기(
        test_rows, graph, seen, nearby, word_id, 32, g318.g315q.씨앗 + 101
    )
    device = g318.g312.k104.configure_device(False)
    model, probe, char2idx, _idx2char, frame_table, _anchor = g318.g312.k104.load_anchor(
        str(g318.g312.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    valid = [query for query in queries if all(
        g318.g312.예측가능(surface[word], char2idx) for word in query[4]
    )][:16]
    baselines, targets, groups, _ = g318.g312.시험선택(
        model, valid, test, surface, char2idx, device
    )
    rows = []
    def printable(value):
        return value.hex() if isinstance(value, bytes) else value
    for query, baseline, target in zip(valid, baselines, targets):
        _digest, _pair, source, _actual, candidates = query
        maps = g318.g312.g271.contribution_maps(graph, source, candidates)
        scores = g318.g312.g271.scores_from_maps(maps, candidates)
        choice, confidence = g318.점수선택(scores, candidates)
        rows.append({"confidence":confidence, "choice":printable(choice),
                     "baseline":printable(baseline), "target":printable(target)})
    checks = {
        "actual_queries": len(rows) >= 8,
        "q12_range": all(0 <= row["confidence"] <= 4096 for row in rows),
        "baseline_aligned": len(baselines) == len(targets) == len(groups) == len(rows),
        "direct_pair_leaks_0": audit["graph_pair_leaks"] == 0,
        "split_overlap_0": split["exact_train_test_overlap"] == 0,
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    print(json.dumps({"checks":checks, "rows":rows[:3]}, ensure_ascii=False,
                     default=g318.g312.g306.json기본))


if __name__ == "__main__":
    main()
