#!/usr/bin/env python3
"""312P 공식 실행 전 실제 자료형·경로·역전파·선택·생성 끝단 연기시험."""

import collections

import GLIM3_312P_CONTINUOUS_GLIM_WORD_LINK_OUTPUT_PATH_TRAINING as m


def main():
    m.external_contract.외부시작 = m.외부시작
    m.g307.외부캐시 = m.캐시
    all_train, all_test, _split = m.g307.외부4천저메모리()
    train_words = all_train[:m.학습문단]
    test_words = all_test[:m.시험문단]
    original, _word_id0, original_frequency = m.g271.build_vocabulary(train_words)
    word_to_address = {word: m.g300.토큰주소(word) for word in original}
    vocabulary = [word_to_address[word] for word in original]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original
    })
    train_rows = m.g300.주소자료(train_words, word_to_address)
    test_rows = m.g300.주소자료(test_words, word_to_address)
    graph = m.g271.build_graph(train_rows, word_id)
    test_seen = m.g300.직접쌍(test_rows, word_id)
    nearby = m.g300.주소가까이(vocabulary, original, frequency)
    queries, _audit = m.g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, 2, m.씨앗 + 1
    )
    device = m.k104.configure_device(False)
    model, probe, char2idx, idx2char, frame_table, _anchor = m.k104.load_anchor(
        str(m.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    labels, groups = m.g306.빈도층들(vocabulary, frequency)
    label_map, _fixed = m.g306.빈도층뒤섞기(groups, len(vocabulary), m.씨앗 + 2)
    events, _event_audit = m.학습사건만들기(
        train_words, word_to_address, word_id, list(original), labels, groups,
        label_map, char2idx,
    )
    role = m.g310.학습대상켜기(model)
    char_loss, semantic_loss = m.묶음손실(
        model, events[:2], char2idx, device, {}, "주력"
    )
    (char_loss + semantic_loss).backward()
    choices, targets, _groups, semantic_audit = m.시험선택(
        model, queries, test_words, dict(zip(vocabulary, original)), char2idx, device
    )
    generation = m.생성(model, char2idx, idx2char, device)
    print({
        "events": len(events),
        "queries": len(targets),
        "char_loss": float(char_loss),
        "semantic_loss": float(semantic_loss),
        "gradient": float(role.weight.grad.abs().sum()),
        "generation_chars": len(generation["continuation"]),
        "activation": semantic_audit["activation_rate"],
        "actual_types": [type(events).__name__, type(queries).__name__, type(choices).__name__],
    })


if __name__ == "__main__":
    main()
