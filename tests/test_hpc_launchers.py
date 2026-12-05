"""Local launcher contracts using mock tools; no container, data, or scheduler."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / 'scripts/hpc/run_container.sh'
JOB = ROOT / 'jobs/experiment.sbatch'


class LauncherTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='hpc launcher ')
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)
        self.bin = self.base / 'bin'
        self.bin.mkdir()
        self.capture = self.base / 'argv.json'
        for name, body in {
            'singularity': 'import json, os, sys\njson.dump(sys.argv[1:], open(os.environ["CAPTURE"], "w"))\n',
            'git': 'print("mock-revision")\n',
        }.items():
            path = self.bin / name
            # Use the current interpreter without relying on a system python alias.
            import sys
            path.write_text('#!' + sys.executable + '\n' + body)
            path.chmod(0o755)
        self.env = dict(os.environ, PATH=str(self.bin) + os.pathsep + os.environ['PATH'],
                        PROJECT_ROOT=str(self.base), REPO_ROOT=str(ROOT),
                        THE_WELL_DATA_DIR=str(self.base / 'data'),
                        CONTAINER_IMAGE=str(self.base / 'image.sif'),
                        CONTAINER_OVERLAY=str(self.base / 'overlay.ext3'),
                        CAPTURE=str(self.capture))
        (self.base / 'data').mkdir()
        (self.base / 'image.sif').touch()
        (self.base / 'overlay.ext3').touch()

    def run_script(self, *args, script=RUNNER):
        return subprocess.run(['bash', str(script), *args], env=self.env,
                              text=True, capture_output=True)

    def test_argument_preservation_and_read_only_overlay(self):
        sentinel = self.base / 'must-not-exist'
        command = ['python', '-m', 'example', 'path with spaces',
                   'literal=$(touch ' + str(sentinel) + ')', 'quote="hello"', '']
        result = self.run_script('--', *command)
        self.assertEqual(result.returncode, 0, result.stderr)
        argv = json.loads(self.capture.read_text())
        self.assertEqual(argv[-len(command):], command)
        self.assertIn('--nv', argv)
        self.assertIn(self.env['CONTAINER_OVERLAY'] + ':ro', argv)
        self.assertIn('exec "$@"', argv[-len(command)-2])
        self.assertFalse(sentinel.exists())

    def test_cpu_omits_gpu_passthrough(self):
        result = self.run_script('--cpu', '--', 'python', '--version')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn('--nv', json.loads(self.capture.read_text()))

    def test_check_only_does_not_invoke_container(self):
        result = self.run_script('--check-only', '--', 'python', '--version')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('mock-revision', result.stdout)
        self.assertFalse(self.capture.exists())

    def test_missing_overlay_fails(self):
        Path(self.env['CONTAINER_OVERLAY']).unlink()
        result = self.run_script('--', 'python', '--version')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Missing/unreadable file', result.stderr)
        self.assertFalse(self.capture.exists())

    def test_invalid_arguments_and_help(self):
        for args in [[], ['--bad'], ['--']]:
            with self.subTest(args=args):
                self.assertEqual(self.run_script(*args).returncode, 2)
        self.assertEqual(self.run_script('--help').returncode, 0)
        self.assertFalse(self.capture.exists())

    def test_job_delegates_without_submission(self):
        result = self.run_script('--cpu', '--', 'python', 'space arg', script=JOB)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(self.capture.read_text())[-2:], ['python', 'space arg'])

    def test_evaluation_job_delegates_only_to_evaluation(self):
        arguments = ['--mode', 'knn', '--cache-index', 'path with spaces', '--output-dir', 'result']
        for flags in ([], ['--cpu']):
            result = self.run_script(*flags, *arguments, script=ROOT / 'jobs/evaluate.sbatch')
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = json.loads(self.capture.read_text())
            self.assertEqual(argv[-(len(arguments) + 3):], ['python', '-m', 'frozen_eval.evaluate', *arguments])
            self.assertEqual('--nv' in argv, not flags)
            self.assertNotIn('physics_jepa.train_jepa', argv)

    def test_diagnostic_job_uses_cpu_by_default_and_forwards_epochs(self):
        arguments = ['--checkpoint-dir', 'path with spaces', '--epochs', '1', '29', '--output-dir', 'result']
        for flags in ([], ['--gpu']):
            result = self.run_script(*flags, *arguments, script=ROOT / 'jobs/diagnose.sbatch')
            self.assertEqual(result.returncode, 0, result.stderr)
            argv = json.loads(self.capture.read_text())
            self.assertEqual(argv[-(len(arguments) + 3):], ['python', '-m', 'frozen_eval.diagnose', *arguments])
            self.assertEqual('--nv' in argv, bool(flags))
            self.assertNotIn('physics_jepa.train_jepa', argv)


if __name__ == '__main__':
    unittest.main()
