#!/usr/bin/env bash
# GLIM102 검증 패턴 그대로: 커널을 먼저 재시작해 이전 마운트 잔재를 지우고,
# script(1) 로 TTY 를 흉내낸 뒤 승인 대기 시간을 주고 Enter 를 보낸다.
set -uo pipefail
S="${1:-glim103}"
W="${2:-240}"
colab restart-kernel -s "$S" >/dev/null 2>&1
sleep 5
{
  sleep "$W"
  printf '\n'
} | script -qec "colab drivemount -s $S /content/drive" /dev/null
