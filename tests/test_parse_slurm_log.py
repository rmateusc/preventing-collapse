"""Artificial log fixtures verify parsing only; they are not project findings."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts/parse_slurm_log.py'
spec = importlib.util.spec_from_file_location('parse_slurm_log', SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class LogParserTests(unittest.TestCase):
    def test_success_and_reference_capture(self):
        result = module.parse_log('''=== SOURCE REVISION ===
abcdef1234567
=== STARTING VICREG BASELINE ===
out_path: /scratch/example
config.yaml ConvEncoder_1.pth
batch 0 loss: 9.5
Epoch 0 val loss: 2.5
Epoch 1 val loss: 1.2e-2
all checkpoints saved to /scratch/example/run
=== TRAINING COMPLETE ===
''')
        self.assertEqual(result['warnings'], [])
        self.assertEqual([r['epoch_index'] for r in result['records']], [None, 0, 1])
        self.assertEqual(result['records'][0]['aggregation'], 'single_batch')
        self.assertEqual(result['records'][2]['value'], .012)
        self.assertTrue(any(r['kind'] == 'git_revision' for r in result['references']))
        self.assertTrue(any(r['value'] == 'ConvEncoder_1.pth' for r in result['references']))
        self.assertEqual(result['completion_markers'][-1]['marker'], 'job_complete')

    def test_missing_fields_and_incomplete_run(self):
        result = module.parse_log('unrelated text\nEpoch 0 val loss: 1.0\n')
        self.assertEqual(result['references'], [])
        self.assertTrue(any('completion' in w for w in result['warnings']))
        self.assertEqual(result['records'][0]['line_number'], 2)

    def test_duplicates_restarts_and_attempts_retained(self):
        result = module.parse_log('''=== STARTING VICREG BASELINE ===
Epoch 1 val loss: 2
Epoch 1 val loss: 3
Epoch 0 val loss: 4
=== TRAINING COMPLETE ===
=== STARTING VICREG BASELINE ===
Epoch 0 val loss: 5
''')
        self.assertEqual(len(result['records']), 4)
        self.assertEqual(result['records'][-1]['attempt'], 2)
        for text in ['duplicate', 'decreased', 'Multiple attempts', 'Final attempt']:
            self.assertTrue(any(text in w for w in result['warnings']))

    def test_malformed_and_nonfinite(self):
        result = module.parse_log('''Epoch 0 val loss: nan
Epoch 1 val loss: inf
Epoch 2 val loss: wrong
Epoch bad val loss: 5
Epoch 3 val loss:
batch 0 loss: nope
''')
        self.assertEqual(result['records'], [])
        self.assertTrue(any('No valid epoch' in w for w in result['warnings']))
        self.assertGreaterEqual(len(result['warnings']), 8)

    def test_ansi_and_progress_carriage_returns(self):
        result = module.parse_log('\x1b[32mEpoch 0 val loss: 1.5\x1b[0m\rprogress\rEpoch 1 val loss: 0\n')
        self.assertEqual([r['value'] for r in result['records']], [1.5, 0])

    def test_cli_export_and_refuse_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / 'fixture.out'
            log.write_text('Epoch 0 val loss: 1.25\nall checkpoints saved to /scratch/mock\n')
            output = Path(tmp) / 'output'
            command = [sys.executable, str(SCRIPT), str(log), '--output-dir', str(output)]
            first = subprocess.run(command, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            parsed = json.loads((output / 'parsed_log.json').read_text())
            self.assertEqual(len(parsed['source']['sha256']), 64)
            with (output / 'pretraining_metrics.csv').open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]['epoch_index'], '0')
            self.assertEqual(rows[0]['batch_index'], '')
            self.assertNotEqual(subprocess.run(command, capture_output=True).returncode, 0)


if __name__ == '__main__':
    unittest.main()
