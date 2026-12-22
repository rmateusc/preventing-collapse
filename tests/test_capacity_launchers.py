"""Mocked HPC tools: tests never contact Slurm or execute the container runtime."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class CapacityLauncherTests(unittest.TestCase):
    def test_submission_modes_reuse_existing_helpers(self):
        with tempfile.TemporaryDirectory(prefix='capacity launcher ') as tmp:
            root = Path(tmp)
            helpers = root / 'physical-representation-learning/scripts/hpc'
            helpers.mkdir(parents=True)
            capture = root / 'captured.txt'
            (helpers / 'job_control.sh').write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\n')
            (helpers / 'run_container.sh').write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$CAPTURE"\necho "Source revision: synthetic"\necho 27\n')
            env = {**os.environ, 'PROJECT_ROOT': str(root), 'REPO_ROOT': str(ROOT), 'CAPTURE': str(capture)}
            command = ['bash', str(ROOT / 'scripts/hpc/submit_capacity.sh')]
            smoke = root / 'spectral-smoke'
            result = subprocess.run(command + ['spectral', 'feasibility', str(smoke)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = capture.read_text()
            self.assertIn('--time=00:30:00', args)
            self.assertIn(str(smoke / 'submission'), args)
            capture.write_text('')
            full = root / 'spectral-full'
            report = smoke / 'feasibility.json'
            result = subprocess.run(command + ['spectral', 'full', str(full), str(report), '30'], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            args = capture.read_text()
            self.assertIn('require-completed', args)
            self.assertIn('preventing_collapse.capacity_plan', args)
            self.assertIn('--cpu', args)
            self.assertIn('--time=27:00:00', args)
            self.assertIn(str(ROOT / 'scripts/hpc/capacity.sbatch'), args)
            for bad in (['unknown', 'feasibility', str(full)], ['vicreg', 'full', str(full)],
                        ['vicreg', 'feasibility', 'relative/path']):
                result = subprocess.run(command + bad, env=env, capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)

    def test_batch_argv_offline_destination_and_recovery(self):
        with tempfile.TemporaryDirectory(prefix='capacity batch ') as tmp:
            root = Path(tmp)
            helpers = root / 'physical-representation-learning/scripts/hpc'
            helpers.mkdir(parents=True)
            capture = root / 'captured.txt'
            (helpers / 'run_container.sh').write_text(
                '#!/bin/bash\nprintf "%s\\n" "$@" > "$CAPTURE"\n'
                'printf "%s/%s/%s\\n" "$WANDB_MODE" "$WANDB_ENTITY" "$WANDB_PROJECT" >> "$CAPTURE"\n')
            env = {**os.environ, 'PROJECT_ROOT': str(root), 'REPO_ROOT': str(ROOT), 'CAPTURE': str(capture),
                   'EXPERIMENT_DIR': str(root / 'run'), 'CAPACITY_CRITERION': 'spectral',
                   'CAPACITY_VARIANCE': '5.0', 'WANDB_MODE': 'online', 'WANDB_ENTITY': 'wrong'}
            command = ['bash', str(ROOT / 'scripts/hpc/capacity.sbatch')]
            for mode in ('feasibility', 'full'):
                env['CAPACITY_MODE'] = mode
                result = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                args = capture.read_text()
                self.assertIn('out_path=' + str(root / 'run/outputs'), args)
                self.assertIn('train.spectral.variance_coeff=5.0', args)
                self.assertIn('offline/preventing-collapse/experiment', args)
                self.assertIn('--feasibility' if mode == 'feasibility' else '--recover', args)


if __name__ == '__main__':
    unittest.main()
