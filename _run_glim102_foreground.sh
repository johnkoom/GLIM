#!/usr/bin/env bash
set -euo pipefail
exec /home/johnkoom/.local/bin/colab exec -s glim102b -f ./_glim102_foreground_cell.py --timeout 15000
