#!/usr/bin/env bash
set -euo pipefail
colab restart-kernel -s glim102b >/dev/null
{
  sleep 45
  printf '\n'
} | script -qec 'colab drivemount -s glim102b /content/drive' /dev/null
