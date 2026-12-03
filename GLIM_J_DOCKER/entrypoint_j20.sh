#!/bin/sh
set -eu

exec python /app/GLIM_J_20_COLAB.py serve \
  --manifest "${GLIM_MANIFEST:-/app/model/glim_j20_manifest.json}" \
  --device "${GLIM_DEVICE:-cuda}" \
  --host "${GLIM_HOST:-0.0.0.0}" \
  --port "${GLIM_PORT:-8000}" \
  --model-name "${SERVED_MODEL_NAME:-glim-hangul-binary-lm-j20}"
