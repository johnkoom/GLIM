"""Supervisor rejection and cap tests; no natural inputs or research approval."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent


class WatchChecks(unittest.TestCase):
    def test_mock_approval_cannot_change_bound_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            contract = {'authorization': str(root / 'UNIT_TEST_AUTH.json'),
                        'output': str(root / 'bound')}
            path = root / 'contract.json'
            path.write_text(json.dumps(contract), encoding='utf-8')
            (root / 'UNIT_TEST_AUTH.json').write_text(json.dumps({
                'approved': True, 'purpose': 'unit_test_mock_not_research_authorization',
                'contract_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}), encoding='utf-8')
            other = root / 'other'
            result = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'watch.py'),
                                     '--contract', str(path), '--output', str(other)],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('OUTPUT_BINDING_MISMATCH', result.stderr)
            self.assertFalse(other.exists())

    def test_resource_cap_kills_owned_fixture_child(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')}
            contract = {'config': {'scope': 'IMPLEMENTATION_FIXTURE'},
                        'limits': {'wall_seconds': 5, 'cpu_seconds': 5,
                                   'memory_bytes': 1024, 'disk_bytes': 8388608},
                        'source_hashes': sources}
            path = root / 'contract.json'
            path.write_text(json.dumps(contract), encoding='utf-8')
            output = root / 'out'
            result = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'watch.py'),
                                     '--fixture', '--contract', str(path), '--output', str(output)],
                                    capture_output=True, text=True, encoding='utf-8')
            self.assertNotEqual(result.returncode, 0)
            watch = json.loads((output / 'WATCH.json').read_text(encoding='utf-8'))
            self.assertEqual(watch['reason'], 'MEMORY_CAP')
            self.assertEqual(watch['status'], 'CAPPED')
            # START remains a one-shot tombstone; another call cannot launch.
            repeated = subprocess.run([sys.executable, '-X', 'utf8', str(HERE / 'watch.py'),
                                       '--fixture', '--contract', str(path), '--output', str(output)],
                                      capture_output=True, text=True, encoding='utf-8')
            self.assertNotEqual(repeated.returncode, 0)
            self.assertIn('ONE_SHOT_OUTPUT_ALREADY_STARTED', repeated.stderr)


if __name__ == '__main__':
    unittest.main()
