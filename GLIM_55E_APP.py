#!/usr/bin/env python3
"""GLIM55E 근사 굴림 장부와 GLIM50을 비교하는 웹앱."""

from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
from pathlib import Path

import GLIM_55E_ROLLING_LEDGER_SCALE_COMPRESSION_LOCAL as experiment


ApproxRollingLedgerScanner = experiment.RollingLedgerScanner

import GLIM_55F_APP as exact_app  # noqa: E402


EXPERIMENT_NAME = "GLIM55E_ROLLING_LEDGER_SCALE_COMPRESSION"
experiment.EXPERIMENT_NAME = EXPERIMENT_NAME
experiment.RollingLedgerScanner = ApproxRollingLedgerScanner
exact_app.EXPERIMENT_NAME = EXPERIMENT_NAME
exact_app.ui.HTML = exact_app.ui.HTML.replace("GLIM55F", "GLIM55E").replace(
    "정확 굴림 연결장부", "근사 굴림 연결장부"
)
exact_app.ui.experiment = experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        default="glim_50_finite_role_replay_2g_ep1.pt",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55e_rolling_ledger_scale_sidecar.pt",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8774)
    args = parser.parse_args()
    runtime = exact_app.Runtime(
        Path(args.checkpoint).resolve(), Path(args.sidecar).resolve()
    )
    print(
        f"[MODEL] {EXPERIMENT_NAME} device={runtime.device} "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e}"
    )
    server = ThreadingHTTPServer(
        (args.host, args.port), exact_app.ui.make_handler(runtime)
    )
    print(f"[URL] http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
