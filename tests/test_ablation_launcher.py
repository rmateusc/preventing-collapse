"""Hermetic host-payload checks: no real container, scheduler, data or GPU."""
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/'scripts/run_spectral_ablation.sh'


@pytest.fixture
def environment(tmp_path):
    bin_dir = tmp_path/'bin'
    bin_dir.mkdir()
    def executable(name, source):
        path = bin_dir/name
        path.write_text(source)
        path.chmod(0o755)
    executable('git', '#!/bin/bash\ncase "$*" in\n*"rev-parse HEAD"*) echo "${MOCK_REVISION:-synthetic-sha}";;\n*"status --porcelain"*) [[ ${MOCK_DIRTY:-0} == 0 ]] || echo " M changed.py";;\nesac\n')
    executable('flock', '#!'+sys.executable+'\nimport fcntl,sys\ntry: fcntl.flock(int(sys.argv[-1]), fcntl.LOCK_EX|fcntl.LOCK_NB)\nexcept BlockingIOError: sys.exit(1)\n')
    capture = tmp_path/'capture.json'
    runner_python = tmp_path/'runner.py'
    runner_python.write_text('''import json,os,sys,time
from pathlib import Path
keys=('JEPA_OUT_PATH','JEPA_CACHE_PATH','THE_WELL_DATA_DIR','WANDB_MODE','WANDB_DIR','WANDB_NAME','WANDB_RUN_GROUP','REPO_ROOT')
Path(os.environ['CAPTURE']).write_text(json.dumps({'args':sys.argv[1:],'env':{k:os.environ[k] for k in keys}}))
block=os.environ.get('MOCK_BLOCK_FILE')
started=time.monotonic()
while block and Path(block).exists() and time.monotonic()-started<10: time.sleep(.02)
sys.exit(int(os.environ.get('MOCK_RUNNER_EXIT','0')))
''')
    runner = tmp_path/'runner.sh'
    runner.write_text('#!/bin/bash\nexec '+shlex.quote(sys.executable)+' '+shlex.quote(str(runner_python))+' "$@"\n')
    env = dict(os.environ, PATH=str(bin_dir)+os.pathsep+os.environ['PATH'],
               PROJECT_ROOT=str(tmp_path/'project'), REPO_ROOT=str(tmp_path/'repo'),
               ABLATION_ROOT=str(tmp_path/'campaign'), ABLATION_RUNNER=str(runner), CAPTURE=str(capture))
    return env, capture


def run(env, condition='channel-only'):
    return subprocess.run(['bash',str(SCRIPT),condition],env=env,capture_output=True,text=True,timeout=15)


@pytest.mark.parametrize('condition', ['channel-only','variance-only','spectral-only'])
def test_independent_from_scratch_paths_and_native_argv(environment, condition):
    env, capture = environment
    result = run(env,condition)
    assert result.returncode == 0, result.stderr
    record = json.loads(capture.read_text())
    assert record['args'] == ['--','python','-m','preventing_collapse.train',
                              'configs/train_activematter_spectral_'+condition.replace('-','_')+'.yaml']
    assert record['env']['WANDB_MODE'] == 'offline'
    assert record['env']['WANDB_NAME'] == 'multilevel-spectral-'+condition
    assert record['env']['WANDB_RUN_GROUP'] == 'multilevel-spectral-'+condition
    assert record['env']['WANDB_DIR'] == str(Path(env['ABLATION_ROOT'])/condition)
    assert record['env']['JEPA_OUT_PATH'] == str(Path(env['ABLATION_ROOT'])/'checkpoints')
    assert 'initializing from scratch' in result.stdout


@pytest.mark.parametrize('filename', ['last.pt','last.prev.pt'])
def test_requeue_requests_shared_auto_only_with_durable_state(environment, filename):
    env, capture = environment
    run_dir = Path(env['ABLATION_ROOT'])/'checkpoints/ablations/channel-only/run'
    run_dir.mkdir(parents=True)
    (run_dir/filename).write_text('synthetic discovery sentinel; never loaded')
    result = run(env)
    assert result.returncode == 0, result.stderr
    assert json.loads(capture.read_text())['args'][-2:] == ['--resume','auto']


def test_first_epoch_interruption_restarts_without_loading_temporary_file(environment):
    env, capture = environment
    run_dir = Path(env['ABLATION_ROOT'])/'checkpoints/ablations/channel-only/run'
    run_dir.mkdir(parents=True)
    (run_dir/'last.pt.tmp').write_text('interrupted first write')
    result = run(env)
    assert result.returncode == 0, result.stderr
    assert '--resume' not in json.loads(capture.read_text())['args']
    assert 'first epoch may be repeated' in result.stdout


def test_existing_weights_without_recovery_fail_closed(environment):
    env, capture = environment
    run_dir = Path(env['ABLATION_ROOT'])/'checkpoints/ablations/channel-only/run'
    run_dir.mkdir(parents=True)
    (run_dir/'ConvEncoder_1.pth').write_text('synthetic')
    result = run(env)
    assert result.returncode != 0 and not capture.exists()
    assert 'inspect rather than restart' in result.stderr


def test_source_change_dirty_code_and_invalid_conditions_rejected(environment):
    env, capture = environment
    assert run(env).returncode == 0
    capture.unlink()
    result = run(dict(env,MOCK_REVISION='different'))
    assert result.returncode != 0 and 'Source changed' in result.stderr and not capture.exists()
    result = run(dict(env,MOCK_DIRTY='1'))
    assert result.returncode != 0 and not capture.exists()
    assert run(env,'full-spectral').returncode == 2


def test_same_condition_lock_prevents_duplicate_writer(environment):
    env, capture = environment
    block = Path(env['ABLATION_ROOT']).parent/'block'
    block.touch()
    process = subprocess.Popen(['bash',str(SCRIPT),'channel-only'],env=dict(env,MOCK_BLOCK_FILE=str(block)),
                               stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
    try:
        deadline = time.monotonic()+5
        while not capture.exists() and time.monotonic()<deadline:
            time.sleep(.02)
        assert capture.exists()
        second = run(env)
        assert second.returncode != 0 and 'writer already holds' in second.stderr
    finally:
        block.unlink(missing_ok=True)
        process.communicate(timeout=15)
    assert process.returncode == 0


def test_payload_propagates_container_failure(environment):
    env, _ = environment
    assert run(dict(env,MOCK_RUNNER_EXIT='7')).returncode == 7
