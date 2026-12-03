#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 214H 숨은 프로세스 전용 지연 불러오기 입구.

이 모듈 자체는 숨은 생성기와 숨은 채점기를 불러오지 않는다. Windows의
``spawn`` 자식이 실제 진입 함수를 호출한 뒤에만 정확히 한 역할 모듈을
불러온다. 따라서 조정기와 공개 학습기 주소공간에는 숨은 세계 코드가
들어오지 않는다.
"""

from __future__ import annotations

import importlib
import json
import sys
from typing import Any, Iterable, Optional


GENERATOR_MODULE = "GLIM3_214H_HIDDEN_" + "GENERATOR"
SCORER_MODULE = "GLIM3_214H_HIDDEN_" + "SCORER"


def generator_process_entry(
    public_send: Any,
    control_recv: Any,
    secret_reveal_send: Any,
    mode: str,
    seeds: Iterable[int],
    worlds_per_seed: int,
    fixed_nonce_for_test: Optional[bytes],
) -> None:
    """생성기 자식 안에서만 생성기 모듈을 지연 불러온다."""
    module = importlib.import_module(GENERATOR_MODULE)
    module.generator_worker(
        public_send,
        control_recv,
        secret_reveal_send,
        str(mode),
        tuple(int(seed) for seed in seeds),
        int(worlds_per_seed),
        fixed_nonce_for_test,
    )


def scorer_process_entry(
    secret_reveal_recv: Any,
    request_recv: Any,
    result_send: Any,
    commitment: str,
    worlds_per_seed: int,
) -> None:
    """채점기 자식 안에서만 채점기 모듈을 지연 불러온다."""
    module = importlib.import_module(SCORER_MODULE)
    module.hidden_scorer_worker(
        secret_reveal_recv,
        request_recv,
        result_send,
        str(commitment),
        int(worlds_per_seed),
    )


def hidden_bootstrap_selftest() -> dict[str, Any]:
    imported = sorted(
        name for name in sys.modules if name.startswith("GLIM3_214H_HIDDEN_")
    )
    forbidden = [
        name
        for name in imported
        if name.endswith("GENERATOR") or name.endswith("SCORER")
    ]
    if forbidden:
        raise AssertionError("hidden role imported before entry")
    return {
        "lazy_import": 1,
        "hidden_role_imports": 0,
        "bootstrap_module": __name__,
    }


if __name__ == "__main__":
    print(json.dumps(hidden_bootstrap_selftest(), ensure_ascii=False, sort_keys=True))
