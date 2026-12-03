# SPDX-License-Identifier: Apache-2.0
"""20 Hz NVML J/step telemetry wrapper + HALO E2E geomean helper."""

from __future__ import annotations

import math
import statistics
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)


@dataclass(frozen=True)
class TelemetryReport:
    """Steady-state wall time, energy/step, and HALO compliance disclaimer."""

    wall_s: float
    steps: int
    total_tokens: int
    sample_count: int
    mean_watts: float
    energy_joules: float
    joules_per_step: float
    tokens_per_joule: float
    step_time_ms: float
    backend: str
    disclaimer: str = ENERGY_VARIANCE_DISCLAIMER


class NvmlTelemetryHarness:
    """Thread-safe 20 Hz NVML sampler enforcing Lock + not thread.is_alive() pre-shutdown."""

    def __init__(
        self, *, sample_hz: float = 20.0, gpu_index: int = 0, power_reader: Callable[[], float] | None = None
    ) -> None:
        if sample_hz <= 0.0:
            raise ValueError(f"sample_hz must be positive, got {sample_hz}")
        self.sample_hz, self.gpu_index = float(sample_hz), int(gpu_index)
        self._injected_reader = power_reader
        self._lock, self._stop = threading.Lock(), threading.Event()
        self._thread: threading.Thread | None = None
        self._samples: list[tuple[float, float]] = []
        self._t0, self._t1 = 0.0, 0.0
        self._pynvml: Any = None
        self._nvml_active = False
        self._backend = "mock" if power_reader is not None else "uninitialized"

    def _init_reader(self) -> Callable[[], float]:
        if self._injected_reader is not None:
            self._backend = "injected"
            return self._injected_reader
        try:
            import pynvml  # type: ignore[import-not-found]

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
            self._pynvml, self._nvml_active, self._backend = pynvml, True, "pynvml"
            return lambda: float(pynvml.nvmlDeviceGetPowerUsage(handle)) / 1000.0
        except Exception:
            self._backend = "cpu_noop"
            return lambda: 0.0

    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("NvmlTelemetryHarness is already running")
            self._samples = []
            self._stop.clear()
            reader, period = self._init_reader(), 1.0 / self.sample_hz
            self._t0 = time.monotonic()

            def _loop() -> None:
                while not self._stop.is_set():
                    ts, watts = time.monotonic(), float(reader())
                    with self._lock:
                        self._samples.append((ts, watts))
                    self._stop.wait(period)

            self._thread = threading.Thread(target=_loop, name="wc-opti-nvml-20hz", daemon=True)
            self._thread.start()

    def stop(self, *, steps: int = 1, total_tokens: int = 0) -> TelemetryReport:
        if steps <= 0:
            raise ValueError(f"steps must be positive, got {steps}")
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=2.0)
        with self._lock:
            self._t1 = time.monotonic()
            samples = list(self._samples)
            if self._nvml_active and self._pynvml is not None and (thread is None or not thread.is_alive()):
                self._pynvml.nvmlShutdown()
                self._nvml_active = False
            self._thread = None
        wall_s = max(self._t1 - self._t0, 1e-9)
        energy_j = _integrate_joules(samples, wall_s)
        return TelemetryReport(
            wall_s=wall_s,
            steps=steps,
            total_tokens=total_tokens,
            sample_count=len(samples),
            mean_watts=(energy_j / wall_s) if samples else 0.0,
            energy_joules=energy_j,
            joules_per_step=energy_j / steps,
            tokens_per_joule=(total_tokens / energy_j) if energy_j > 0.0 else 0.0,
            step_time_ms=(wall_s / steps) * 1000.0,
            backend=self._backend,
        )


def _integrate_joules(samples: Sequence[tuple[float, float]], wall_s: float) -> float:
    if not samples:
        return 0.0
    if len(samples) == 1:
        return max(samples[0][1], 0.0) * wall_s
    return sum(
        0.5 * (max(w0, 0.0) + max(w1, 0.0)) * max(t1 - t0, 0.0)
        for (t0, w0), (t1, w1) in zip(samples[:-1], samples[1:])
    )


def e2e_geomean_speedup(
    base_points: Sequence[Sequence[float]], head_points: Sequence[Sequence[float]], *, noise_floor: float = 0.01
) -> dict[str, Any]:
    """HALO judging.py-aligned per-point median ratio with noise guard and E2E geomean."""
    if not base_points or len(base_points) != len(head_points):
        raise ValueError("base_points and head_points must be non-empty and equal length")
    ratios: list[float] = []
    for base, head in zip(base_points, head_points):
        b_med, h_med = statistics.median(base), statistics.median(head)
        if b_med <= 0.0 or h_med <= 0.0:
            raise ValueError("Throughput measurements must be strictly positive")
        ratio = h_med / b_med
        ratios.append(1.0 if abs(ratio - 1.0) < noise_floor else ratio)
    return {"point_speedups": ratios, "e2e_geomean": math.exp(statistics.fmean(math.log(r) for r in ratios))}
