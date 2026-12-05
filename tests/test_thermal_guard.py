"""scripts/thermal_guard.sh against harmless `sleep` jobs and a fake temperature file.

Only processes started here are ever signalled: the guard's own Popen handle and the process
group the guard created for its job (its id is read from the guard's start-up line).
"""
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

GUARD = Path(__file__).resolve().parent.parent / "scripts" / "thermal_guard.sh"
JOB = ["bash", "-c", "(sleep 300 &); sleep 300"]  # leaves one reparented descendant in the group


def wait_for(cond, timeout=8.0):
    end = time.time() + timeout
    while time.time() < end:
        value = cond()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("condition not reached in time")


def group_members(pgid):
    out = subprocess.run(["pgrep", "-g", str(pgid)], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out]


def state(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return None


class Guarded:
    def __init__(self, tmp_path, *options, job=JOB, temp="50000"):
        self.temp_file = tmp_path / "temp"
        self.temp_file.write_text(temp)
        self.log_file = tmp_path / "guard.log"
        env = dict(os.environ, THERMAL_GUARD_TEMP_FILE=str(self.temp_file))
        self.proc = subprocess.Popen(
            ["bash", str(GUARD), "--poll", "0.1", "--log", str(self.log_file), *options, "--", *job],
            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.pgid = None

    def log(self):
        return self.log_file.read_text() if self.log_file.exists() else ""

    def wait_started(self):
        m = wait_for(lambda: re.search(r"guarding pid (\d+) \(process group (\d+)\)", self.log()))
        assert m.group(1) == m.group(2)
        self.pgid = int(m.group(2))
        wait_for(lambda: len(group_members(self.pgid)) >= 2)  # bash execs the last sleep
        return self

    def set_temp(self, value):
        self.temp_file.write_text(str(value))

    def states(self):
        return {state(p) for p in group_members(self.pgid)} - {None}

    def cleanup(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        if self.pgid is not None:
            try:
                os.killpg(self.pgid, signal.SIGKILL)  # the group the guard created for this test's job
            except ProcessLookupError:
                pass


@pytest.fixture
def guarded(tmp_path):
    started = []

    def start(*options, **kwargs):
        g = Guarded(tmp_path, *options, **kwargs)
        started.append(g)
        return g

    yield start
    for g in started:
        g.cleanup()


def test_defaults_and_test_mode_banner(guarded):
    g = guarded().wait_started()
    log = g.log()
    assert "freeze >= 90 C, resume <= 86 C, kill >= 94 C for 4 samples" in log
    assert "TEST MODE" in log and "DOES NOT PROTECT THE MACHINE" in log and str(g.temp_file) in log
    assert log.index("TEST MODE") < log.index("guarding pid")


def test_freezes_whole_group_with_hysteresis_and_stops_job_when_interrupted(guarded):
    g = guarded("--hot", "60", "--cool", "55", "--kill", "70").wait_started()
    assert "T" not in g.states()
    g.set_temp(61000)
    wait_for(lambda: g.states() == {"T"})          # every member, including the reparented sleep
    assert len(group_members(g.pgid)) >= 2
    g.set_temp(57000)
    time.sleep(0.5)
    assert g.states() == {"T"}                     # between cool and hot: stays frozen
    g.set_temp(55000)
    wait_for(lambda: "T" not in g.states())
    g.set_temp(65000)
    wait_for(lambda: g.states() == {"T"})
    g.proc.terminate()                             # interrupted while the job is frozen
    assert g.proc.wait(timeout=15) == 130
    assert group_members(g.pgid) == []             # nothing left running unguarded, nothing left frozen
    assert "stopping the job" in g.log() and "job resumed" in g.log()


@pytest.mark.parametrize("bad", ["", "garbage", "0", "999999"])
def test_unreadable_or_implausible_sensor_freezes_the_job(guarded, bad):
    g = guarded("--hot", "60", "--cool", "55", "--kill", "70").wait_started()
    g.set_temp(bad)
    wait_for(lambda: g.states() == {"T"})
    wait_for(lambda: "SENSOR READ FAILED" in g.log() and "UNSAFE" in g.log())  # logged right after the freeze
    time.sleep(0.5)
    assert g.states() == {"T"} and g.proc.poll() is None   # stays frozen, is not killed
    g.set_temp(58000)                                      # readable again but not yet cool
    time.sleep(0.4)
    assert g.states() == {"T"}
    g.set_temp(50000)
    wait_for(lambda: "T" not in g.states())
    wait_for(lambda: "sensor readable again" in g.log())


def test_missing_sensor_file_freezes_the_job(guarded):
    g = guarded("--hot", "60", "--cool", "55", "--kill", "70").wait_started()
    g.temp_file.unlink()
    wait_for(lambda: g.states() == {"T"})
    wait_for(lambda: "SENSOR READ FAILED" in g.log())


def test_kill_needs_consecutive_samples(guarded):
    g = guarded("--hot", "60", "--cool", "55", "--kill", "70", "--kill-samples", "1000").wait_started()
    g.set_temp(75000)
    wait_for(lambda: g.states() == {"T"})
    time.sleep(1.0)                                # ~10 samples above the kill threshold: frozen, not killed
    assert g.proc.poll() is None and g.states() == {"T"} and "EMERGENCY" not in g.log()


def test_kill_after_consecutive_samples(guarded):
    g = guarded("--hot", "60", "--cool", "55", "--kill", "70", "--kill-samples", "3").wait_started()
    g.set_temp(75000)
    assert g.proc.wait(timeout=20) == 137
    assert group_members(g.pgid) == []
    log = g.log()
    assert "EMERGENCY" in log and log.index("job frozen") < log.index("EMERGENCY")


def test_exit_status_is_passed_through(tmp_path):
    env = dict(os.environ, THERMAL_GUARD_TEMP_FILE=str(tmp_path / "t"))
    (tmp_path / "t").write_text("50000")
    r = subprocess.run(["bash", str(GUARD), "--poll", "0.1", "--", "bash", "-c", "exit 7"], env=env, capture_output=True, timeout=30)
    assert r.returncode == 7


def test_rejects_inconsistent_thresholds():
    r = subprocess.run(["bash", str(GUARD), "--hot", "90", "--kill", "90", "--", "true"], capture_output=True, timeout=30)
    assert r.returncode == 2


def test_job_stops_itself_when_the_guard_disappears():
    """SIGKILL of the guard cannot be handled by the guard; the training entry point watches for it."""
    fake_guard = subprocess.Popen(["sleep", "120"])
    code = "import time; from preventing_collapse.train import start_guard_watchdog; assert start_guard_watchdog(); print('up', flush=True); time.sleep(120)"
    job = subprocess.Popen([sys.executable, "-c", code], env=dict(os.environ, THERMAL_GUARD_PID=str(fake_guard.pid)),
                           stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        assert job.stdout.readline().strip() == "up"
        time.sleep(2.5)
        assert job.poll() is None                  # guard alive: job keeps running
        fake_guard.kill()
        fake_guard.wait()
        assert job.wait(timeout=15) == -signal.SIGTERM
    finally:
        for p in (fake_guard, job):
            if p.poll() is None:
                p.kill()


def test_a_zone_that_disappears_is_an_invalid_read_even_if_others_still_answer(tmp_path):
    """If the hottest zone vanished, the maximum over the rest would under-read: freeze instead."""
    zones = tmp_path / "zones"
    zones.mkdir()
    for i, value in enumerate(["40000", "45000", "50000"]):
        (zones / f"zone{i}").write_text(value)
    log_file = tmp_path / "guard.log"
    env = dict(os.environ, THERMAL_GUARD_TEMP_FILE=str(zones / "zone*"))
    proc = subprocess.Popen(
        ["bash", str(GUARD), "--poll", "0.1", "--hot", "60", "--cool", "55", "--kill", "70", "--log", str(log_file), "--", *JOB],
        env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pgid = None
    try:
        log = lambda: log_file.read_text() if log_file.exists() else ""
        m = wait_for(lambda: re.search(r"guarding pid (\d+) \(process group (\d+)\)", log()))
        pgid = int(m.group(2))
        assert "watching 3 thermal zone(s)" in log()
        wait_for(lambda: len(group_members(pgid)) >= 2)
        states = lambda: {state(p) for p in group_members(pgid)} - {None}
        time.sleep(0.4)
        assert "T" not in states()                         # 50 C, all zones fine
        (zones / "zone2").unlink()                         # the hottest zone goes away; the others read 40 / 45
        wait_for(lambda: states() == {"T"})
        wait_for(lambda: "SENSOR READ FAILED" in log() and "zone2 unreadable" in log())
        (zones / "zone1").write_text("oops")               # a second failure does not matter; still frozen
        time.sleep(0.4)
        assert states() == {"T"} and proc.poll() is None
        (zones / "zone1").write_text("45000")
        (zones / "zone2").write_text("58000")              # back, but hotter than --cool: stay frozen
        time.sleep(0.4)
        assert states() == {"T"}
        (zones / "zone2").write_text("50000")
        wait_for(lambda: "T" not in states())
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)            # the group the guard created for this test's job
            except ProcessLookupError:
                pass


def test_no_readable_zone_at_startup_keeps_the_job_frozen(tmp_path):
    env = dict(os.environ, THERMAL_GUARD_TEMP_FILE=str(tmp_path / "does-not-exist*"))
    log_file = tmp_path / "g2.log"
    proc = subprocess.Popen(["bash", str(GUARD), "--poll", "0.1", "--log", str(log_file), "--", *JOB],
                            env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    pgid = None
    try:
        m = wait_for(lambda: re.search(r"process group (\d+)\)", log_file.read_text() if log_file.exists() else ""))
        pgid = int(m.group(1))
        wait_for(lambda: "no readable thermal zone" in log_file.read_text())
        wait_for(lambda: len(group_members(pgid)) >= 2 and {state(p) for p in group_members(pgid)} - {None} == {"T"})
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except ProcessLookupError:
                pass
