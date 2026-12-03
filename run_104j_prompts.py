#!/usr/bin/env python3
"""104J를 내가 고른 프롬프트로 돌린다. 코드 수정 없이 PROMPTS만 주입."""

import sys

import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j

PROMPTS = (
    "생각이란",                              # 104에 이웃(고민/일/노력) 있음 → 개입 관찰
    "인공지능 컴퓨터는",                      # 기존 관찰 프롬프트
    "철수가 영희를 도왔다. 도움을 받은 사람은",  # 개체 회수
    "봄비가 내리는 저녁",                     # 서사
    "비가 오는 이유는",                       # 인과
)

# generation_suite가 getattr(gen101.core, "PROMPTS", 기본값)로 읽는다.
j.gen101.core.PROMPTS = PROMPTS

sys.argv = [
    "GLIM3_104J_BODY_PREFIX_MUX_LOCAL.py",
    "--results",
    "glim3_104j_prompt_run_results.json",
]
j.main()
