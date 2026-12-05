"""System metrics that wandb's built-in monitor does not capture on this machine.

Checked on the DGX Spark (wandb 0.31.2): the built-in monitor already records GPU utilisation
(gpu.0.gpu), power (gpu.0.powerWatts) and temperature (gpu.0.temp), CPU and RAM. It reports
gpu.0.memory = 0 (unified memory, unsupported by NVML here) and has no CPU thermal zones.
So this module adds only: torch CUDA memory, the hottest /sys/class/thermal zone, and the
time this process spent frozen by the thermal guard (SIGSTOP), seen as gaps in a 1 Hz ticker.
"""
import glob
import threading
import time

import torch


def hottest_zone_c():
    """Hottest /sys/class/thermal zone in deg C, or None if there are no readable zones."""
    best = None
    for path in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(path) as f:
                t = int(f.read().strip()) / 1000.0
        except (OSError, ValueError):
            continue
        best = t if best is None else max(best, t)
    return best


class SystemWatcher:
    """Background 1 Hz sampler. `snapshot()` returns metrics and resets the per-window peak."""

    def __init__(self, interval=1.0, stall_threshold=3.0):
        self.interval = interval
        self.stall_threshold = stall_threshold
        self._lock = threading.Lock()
        self._peak = None
        self._peak_run = None
        self._last = None
        self.paused_s_total = 0.0
        self.pauses_total = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="sysmon", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def _loop(self):
        prev = time.monotonic()
        while not self._stop.wait(self.interval):
            now = time.monotonic()
            gap = now - prev
            prev = now
            t = hottest_zone_c()
            with self._lock:
                if gap > self.stall_threshold:  # the whole process was frozen (thermal guard)
                    self.paused_s_total += gap - self.interval
                    self.pauses_total += 1
                if t is not None:
                    self._last = t
                    self._peak = t if self._peak is None else max(self._peak, t)
                    self._peak_run = t if self._peak_run is None else max(self._peak_run, t)

    def snapshot(self):
        out = {}
        with self._lock:
            now = hottest_zone_c()
            if now is not None:
                peak = now if self._peak is None else max(self._peak, now)
                out["sys/cpu_zone_max_c"] = now
                out["sys/cpu_zone_peak_c"] = peak  # hottest sample since the previous snapshot
                self._peak_run = peak if self._peak_run is None else max(self._peak_run, peak)
                out["sys/cpu_zone_peak_run_c"] = self._peak_run
            self._peak = None
            out["sys/guard_paused_s_total"] = self.paused_s_total
            out["sys/guard_pauses_total"] = self.pauses_total
        if torch.cuda.is_available():
            gb = 1024**3
            out["sys/cuda_mem_allocated_gb"] = torch.cuda.memory_allocated() / gb
            out["sys/cuda_mem_reserved_gb"] = torch.cuda.memory_reserved() / gb
            out["sys/cuda_max_mem_allocated_gb"] = torch.cuda.max_memory_allocated() / gb
        return out
