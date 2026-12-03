#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GPU 버스 회귀검사. CUDA나 학습을 건드리지 않는다."""
import json
import tempfile
import unittest
from pathlib import Path

import glim_gpu_cli as bus


class BusIdentityTests(unittest.TestCase):
    def setUp(self):
        self.processes = {
            11: {
                "ProcessId": 11,
                "Name": "python.exe",
                "CommandLine": "python -u GLIM_132_INTERLEAVE_LOCAL.py",
            },
            12: {
                "ProcessId": 12,
                "Name": "python.exe",
                "CommandLine": "python -u GLIM_634_JBL_50M_LOCAL.py --arm D",
            },
            13: {
                "ProcessId": 13,
                "Name": "python.exe",
                "CommandLine": "python glim_gpu_cli.py status",
            },
        }

    def test_exact_script_matches(self):
        self.assertTrue(bus._pid_matches(self.processes, 11, "GLIM_132_INTERLEAVE_LOCAL.py"))

    def test_script_swap_is_rejected(self):
        self.assertFalse(bus._pid_matches(self.processes, 12, "GLIM_132_INTERLEAVE_LOCAL.py"))

    def test_unregistered_trainer_is_visible(self):
        found = bus._trainer_processes(self.processes)
        self.assertEqual([11, 12], [int(x["ProcessId"]) for x in found])

    def test_bus_cli_is_not_a_trainer(self):
        found = bus._trainer_processes({13: self.processes[13]})
        self.assertEqual([], found)

    def test_required_smoke_blocks_full_start_until_pass(self):
        job = {"requires_smoke": True, "smoke_status": "pending"}
        self.assertFalse(bus._smoke_ready(job))
        job["smoke_status"] = "pass"
        self.assertTrue(bus._smoke_ready(job))

    def test_smoke_json_must_be_marked_and_finite(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "smoke.json"
            path.write_text(
                json.dumps({"smoke": True, "verdict": {"bpc": 3.0}}),
                encoding="utf-8",
            )
            self.assertTrue(bus._smoke_json_valid(path))
            path.write_text(
                json.dumps({"smoke": False, "verdict": {"bpc": 3.0}}),
                encoding="utf-8",
            )
            self.assertFalse(bus._smoke_json_valid(path))


if __name__ == "__main__":
    unittest.main()
