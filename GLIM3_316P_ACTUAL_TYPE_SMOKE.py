#!/usr/bin/env python3
"""GLIM3 316P 실제자료형 끝단 연기시험."""

import gc
import json
import torch

import GLIM3_316P_CCTC_LOSSLESS_SELECTION_CONTEXT_ROLE_DISTILLATION as g316


def main():
    g316.g312.external_contract.외부시작 = g316.g312.외부시작
    g316.g312.g307.외부캐시 = g316.g312.캐시
    train_words, _test_words, split = g316.g312.g307.외부4천저메모리()
    device = g316.g312.k104.configure_device(False)
    base, probe, char2idx, idx2char, frame_table, _anchor = g316.g312.k104.load_anchor(
        str(g316.g312.k104.DEFAULT_CHECKPOINT), device
    )
    del base, probe, frame_table
    events, payload = g316.g315p.사건불러오기(train_words, char2idx)
    model, local_char2idx, local_idx2char, audit, _state = g316.학습팔(
        "주력", events[:2], device
    )
    generated = g316.g315p.생성(model, local_char2idx, local_idx2char, device)
    checks = {
        "real_list_tuple_contract": isinstance(events, list)
        and isinstance(events[0]["candidates"], list),
        "authorized_events": payload.get("authorized_for_315p") is True,
        "candidate_count_8": len(events[0]["candidates"]) == 8,
        "gradient_positive": audit["first_semantic_gradient_l1"] > 0,
        "role_changed": audit["selected_digest_before"] != audit["selected_digest_after"],
        "nonrole_bit_exact": audit["frozen_digest_before"] == audit["frozen_digest_after"],
        "generation_80": len(generated["continuation"]) == 80,
        "split_exact": split["exact_train_test_overlap"] == 0,
    }
    if not all(checks.values()):
        raise AssertionError(checks)
    print(json.dumps({"checks": checks, "audit": audit, "generation": generated},
                     ensure_ascii=False, default=g316.g312.g306.json기본))
    del model
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
