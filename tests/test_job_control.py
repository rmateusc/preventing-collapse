"""Submission/accounting mocks only; never contacts Slurm or HPC."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / 'scripts/hpc/job_control.sh'


class JobControlTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='job control ')
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        bindir = self.root / 'bin'
        bindir.mkdir()
        for name, text in {
            'sbatch': '#!/bin/bash\nprintf "%s\\n" "$@" >> "$CALLS"\nprintf "%s" "$REPLY"\nexit "$SUBMIT_STATUS"\n',
            'sacct': '#!/bin/bash\nprintf "%s\\n" "$ACCOUNTING"\n',
        }.items():
            path = bindir / name
            path.write_text(text)
            path.chmod(0o755)
        self.record = self.root / 'tracking/extract'
        self.env = dict(os.environ, PATH=str(bindir) + os.pathsep + os.environ['PATH'],
                        CALLS=str(self.root / 'calls'), REPLY='58771;cluster', SUBMIT_STATUS='0',
                        ACCOUNTING='58771|COMPLETED|0:0')

    def call(self, mode, *args):
        return subprocess.run(['bash', str(CONTROL), mode, str(self.record), *args],
                              env=self.env, capture_output=True, text=True)

    def test_valid_submission_and_success_gate(self):
        result = self.call('submit', '--', '--mem=16G', 'job with spaces.sbatch')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), '58771')
        self.assertEqual((self.record / 'job_id').read_text(), '58771\n')
        self.assertIn('job with spaces.sbatch', (self.root / 'calls').read_text())
        self.assertEqual(self.call('require-completed').returncode, 0)
        before = (self.root / 'calls').read_text()
        self.assertNotEqual(self.call('submit', '--', 'again.sbatch').returncode, 0)
        self.assertEqual((self.root / 'calls').read_text(), before)

    def test_failed_or_invalid_submission_never_publishes_job_id(self):
        for reply, status in (('', '1'), ('', '0'), ('invalid', '0'), ('0', '0'), ('123\n456', '0')):
            with self.subTest(reply=reply, status=status):
                self.record = self.root / ('record' + str(len(list(self.root.glob('record*')))))
                self.env.update(REPLY=reply, SUBMIT_STATUS=status)
                self.assertNotEqual(self.call('submit', '--', 'job.sbatch').returncode, 0)
                self.assertFalse((self.record / 'job_id').exists())
                self.assertNotEqual(self.call('require-completed').returncode, 0)

    def test_pending_failed_and_nonzero_completion_block_downstream(self):
        self.assertEqual(self.call('submit', '--', 'job.sbatch').returncode, 0)
        for accounting in ('', '58771|PENDING|0:0', '58771|FAILED|1:0', '58771|COMPLETED|1:0'):
            with self.subTest(accounting=accounting):
                self.env['ACCOUNTING'] = accounting
                self.assertNotEqual(self.call('require-completed').returncode, 0)
        self.env['ACCOUNTING'] = '58771|COMPLETED|0:0\n58771|COMPLETED|0:0'
        self.assertNotEqual(self.call('require-completed').returncode, 0)

    def test_shell_chain_stops_after_failed_submission(self):
        chain = self.root / 'chain.sh'
        chain.write_text('set -e\nbash "$CONTROL" submit "$FIRST" -- upstream.sbatch\nbash "$CONTROL" submit "$SECOND" -- dependent.sbatch\n')
        self.env.update(CONTROL=str(CONTROL), FIRST=str(self.record), SECOND=str(self.root / 'dependent'), SUBMIT_STATUS='1')
        result = subprocess.run(['bash', str(chain)], env=self.env, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse((self.root / 'dependent').exists())
        self.assertNotIn('dependent.sbatch', (self.root / 'calls').read_text())

    def test_cpu_memory_defaults_and_gpu_defaults_preserved(self):
        self.assertIn('#SBATCH --mem=16G', (ROOT / 'jobs/diagnose.sbatch').read_text())
        self.assertIn('#SBATCH --partition=n2c48m24', (ROOT / 'jobs/diagnose.sbatch').read_text())
        self.assertIn('#SBATCH --mem=32G', (ROOT / 'jobs/evaluate.sbatch').read_text())
        self.assertIn('#SBATCH --gres=gpu:1', (ROOT / 'jobs/evaluate.sbatch').read_text())
