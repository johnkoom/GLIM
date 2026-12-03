#!/usr/bin/env python3
"""313P 실제 자료형·선택매개변수·역전파·선택·생성 끝단 연기시험."""

import collections

import GLIM3_313P_WORD_LINK_GLYPH_OUTPUT_ASSOCIATIVE_VALUE_TRAINING as m


def main():
    g = m.g312
    g.external_contract.외부시작 = g.외부시작
    g.g307.외부캐시 = g.캐시
    all_train, all_test, _split = g.g307.외부4천저메모리()
    train_words = all_train[:g.학습문단]
    test_words = all_test[:g.시험문단]
    original, _word_id0, original_frequency = g.g271.build_vocabulary(train_words)
    word_to_address = {word: g.g300.토큰주소(word) for word in original}
    vocabulary = [word_to_address[word] for word in original]
    word_id = {word: index for index, word in enumerate(vocabulary)}
    frequency = collections.Counter({
        word_to_address[word]: original_frequency[word] for word in original
    })
    train_rows = g.g300.주소자료(train_words, word_to_address)
    test_rows = g.g300.주소자료(test_words, word_to_address)
    graph = g.g271.build_graph(train_rows, word_id)
    test_seen = g.g300.직접쌍(test_rows, word_id)
    nearby = g.g300.주소가까이(vocabulary, original, frequency)
    queries, _audit = g.g306.시험질의만들기(
        test_rows, graph, test_seen, nearby, word_id, 2, g.씨앗 + 1
    )
    device = g.k104.configure_device(False)
    model, probe, char2idx, idx2char, frame_table, _anchor = g.k104.load_anchor(
        str(g.k104.DEFAULT_CHECKPOINT), device
    )
    del probe, frame_table
    labels, groups = g.g306.빈도층들(vocabulary, frequency)
    label_map, _fixed = g.g306.빈도층뒤섞기(groups, len(vocabulary), g.씨앗 + 2)
    events, _event_audit = g.학습사건만들기(
        train_words, word_to_address, word_id, list(original), labels, groups,
        label_map, char2idx,
    )
    selected = m.학습대상켜기(model)
    char_loss, semantic_loss = g.묶음손실(
        model, events[:2], char2idx, device, {}, "주력"
    )
    (char_loss + semantic_loss).backward()
    choices, targets, _groups, semantic_audit = g.시험선택(
        model, queries, test_words, dict(zip(vocabulary, original)), char2idx, device
    )
    generation = g.생성(model, char2idx, idx2char, device)
    print({
        "events": len(events),
        "queries": len(targets),
        "char_loss": float(char_loss),
        "semantic_loss": float(semantic_loss),
        "gradient": float(selected.grad.abs().sum()),
        "generation_chars": len(generation["continuation"]),
        "activation": semantic_audit["activation_rate"],
        "selected_shape": tuple(selected.shape),
        "actual_types": [type(events).__name__, type(queries).__name__, type(choices).__name__],
    })


if __name__ == "__main__":
    main()
